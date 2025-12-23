# 联调.md

这份文档用于前后端联调：列出后端 API、关键参数、返回结构（不追求规范，只求够用）。

> 数据表结构说明见 [数据说明.md](./数据说明.md)

## 后端地址

- 本地：`http://localhost:8000`

## Meeting 流程总览

1. 前端录音结束，调用 `POST /meetings` 上传音频（multipart）。
2. 后端返回 `meeting_id`，并异步处理（status=processing）。
3. 前端轮询 `GET /meetings/{id}` 或 `GET /meetings/{id}/context`，直到 status=done。
4. done 后，前端拉取：
   - `GET /meetings/{id}/context`：结构化文本（utterances + 可选 llm）
   - `GET /meetings/{id}/messages`：用于编辑/改绑（message_id -> user_id）
   - `GET /users`：用户下拉框数据源
5. 用户编辑完成后，调用 `PUT /meetings/{id}/messages/users` 批量改绑，并重新拉 `context` 刷新 UI。

## API 列表

### 1) 创建 Meeting（上传音频）

- `POST /meetings`
- `Content-Type: multipart/form-data`

表单字段：
- `name` (string, required)
- `description` (string, optional) 会议主题/简介（给 LLM 做逻辑增强用）
- `audio` (file, required) 录音 wav/mp3 等（后端会转成 wav+16k）

响应：
```json
{ "meeting_id": 22, "status": "processing" }
```

### 2) Meeting 列表

- `GET /meetings`

响应（数组）：
```json
[
  {
    "id": 22,
    "name": "xxx",
    "description": "寝室舍友打三角洲",
    "status": "processing|done|failed",
    "error": null,
    "created_at": "2025-12-24T01:10:06.000Z",
    "updated_at": "2025-12-24T01:11:05.000Z"
  }
]
```

### 3) Meeting 详情（用于轮询状态）

- `GET /meetings/{meeting_id}`

响应：
```json
{
  "id": 22,
  "name": "xxx",
  "description": "...",
  "status": "processing|done|failed",
  "error": null,
  "context_ready": true,
  "audio_filename": "meeting.wav",
  "audio_content_type": "audio/wav",
  "created_at": "...",
  "updated_at": "..."
}
```

### 4) Meeting 结构化结果（核心展示）

- `GET /meetings/{meeting_id}/context`

响应：
```json
{
  "meeting_id": 22,
  "name": "xxx",
  "description": "...",
  "status": "processing|done|failed",
  "error": null,
  "context_json": {
    "meeting_id": 22,
    "version": 2,
    "utterances": [
      {
        "message_id": 28,
        "user_id": 30,
        "user_name": "张三",
        "voiceprint_id": 28,
        "start_s": 0.0,
        "end_s": 8.17,
        "text": "..."
      }
    ],
    "llm": {
      "scene_guess": "...",
      "summary": "...",
      "participants": ["张三", "李四"],
      "polished_dialogue": [
        {"start_s": 0.0, "end_s": 8.17, "user_name": "张三", "text": "..."}
      ],
      "notes": ["..."]
    }
  }
}
```

说明：
- `context_json.llm` 只有在配置了 LLM 且调用成功时才会出现；失败时后端会忽略增强。

### 5) 列出 messages（用于编辑/改绑）

- `GET /meetings/{meeting_id}/messages?kind=utterance&limit=2000`

参数：
- `kind`：默认 `utterance`
- `limit`：默认 50，上限 5000

响应：
```json
[
  {
    "id": 28,
    "meeting_id": 22,
    "kind": "utterance",
    "role": "speaker",
    "content": "...",
    "user_id": 30,
    "user_name": "张三",
    "voiceprint_id": 28,
    "start_s": 0.0,
    "end_s": 8.17,
    "created_at": "..."
  }
]
```

### 6) 获取某条 message 对应的音频切片（用于播放按钮）

- `GET /meetings/{meeting_id}/messages/{message_id}/audio`

返回：
- `200 audio/wav`，可直接作为 `<audio src>` 播放。

注意：
- 依赖后端处理时落盘的 `meeting/audios/temp/{meeting_id}/meeting_{meeting_id}.wav`。
- 若 message 没有 `start_s/end_s`，会返回 400。

### 7) 用户列表（下拉框数据源）

- `GET /users`

响应：
```json
[{"id": 30, "name": "张三", "created_at": "..."}]
```

### 8) 新建用户（下拉框里“新增角色”）

- `POST /users`

请求：
```json
{ "name": "王五" }
```

响应：
```json
{ "id": 99, "name": "王五", "created_at": "..." }
```

### 9) 修改用户名称（可选）

- `PATCH /users/{user_id}`

请求：
```json
{ "name": "张三" }
```

### 10) 批量改绑 message -> user（提交编辑）

- `PUT /meetings/{meeting_id}/messages/users`

请求：
```json
{
  "items": [
    {"message_id": 28, "user_id": 30, "user_name": "张三"},
    {"message_id": 29, "user_id": 31}
  ]
}
```

说明：
- `user_name` 可选：若提供，会顺便更新该用户的 name。
- 后端会同步 `voiceprint.user_id`（让未来自动匹配更准）。
- 后端会重建 `meeting_contexts.context_json`，并（如果配置了 LLM）再次生成 `context_json.llm`。

## 前端建议的轮询策略（简版）

- 进入 meeting 详情页：
  - 立即请求 `GET /meetings/{id}`
  - 若 `status=processing`：每 2 秒轮询一次；最多轮询 `N` 次（例如 300 次=10 分钟）
  - 如果 `status=done`：请求 `GET /meetings/{id}/context` 并渲染
  - 如果 `status=failed`：展示 `error`

- 轮询过程中 UI：
  - 展示“处理中/转写中/识别中”的 loading
  - 当 `context_ready=true` 时可以提前请求一次 `context`，拿到 partial/最终结果（当前实现通常在 done 时才完整）

