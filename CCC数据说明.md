# 数据说明（SQLite：backend/data/app.db）

本项目后端使用 SQLite 落库（默认文件：`backend/data/app.db`），SQLAlchemy 模型定义在 `backend/app/models.py`。

核心产品约定：
- **1 Meeting ↔ 1 Audio ↔ 1 MeetingContext**
- **Meeting** 下有多条 **Message(utterance)**
- 每条 utterance 归属一个 **User**，并可关联一个 **Voiceprint**（支持一个 User 多声纹向量）

---

## 1. 表清单（Tables）

- `audios`：音频文件二进制数据（BLOB）
- `meetings`：会议主表（名称/简介/状态/音频外键）
- `meeting_contexts`：会议结构化结果（JSON，前端详情页主要读取）
- `messages`：消息表（主要用作“语音片段 utterance”）
- `users`：说话人/用户表（前端可命名、可手工改绑）
- `voiceprints`：声纹向量库（一个 user 多向量）
- `app_state`：轻量全局状态（例如 unknown_counter）

---

## 2. audios（音频表）

用途：存储上传的原始录音文件（作为 Meeting 的输入）。

主要字段：
- `id`：主键
- `filename`：上传文件名
- `content_type`：MIME（可空）
- `data`：音频二进制内容（BLOB）
- `created_at`：创建时间

关系：
- 1 `audios` ↔ 1 `meetings`（`meetings.audio_id` 外键指向 `audios.id`）

备注：
- 后端处理时会把 BLOB 落盘到临时目录，便于模型推理和调试。

---

## 3. meetings（会议主表）

用途：会议的主对象；承载会议名称、简介（给 LLM 的主题/语境）、处理状态等。

主要字段：
- `id`：主键
- `name`：会议名（创建 meeting 时表单字段 `name`）
- `description`：会议简介/主题（可选，创建 meeting 时表单字段 `description`）
- `audio_id`：外键 -> `audios.id`
- `status`：处理状态（常见：`processing` / `done` / `failed`）
- `error`：失败原因（可空）
- `created_at` / `updated_at`

关系：
- `meetings.audio` -> `audios`
- `meetings.context` -> `meeting_contexts`（一对一）
- `meetings.messages` -> `messages`（一对多）

---

## 4. meeting_contexts（结构化结果表）

用途：存储“会议结构化 JSON”，是前端详情页的主要读取对象：
- 基础层：`utterances`（谁在什么时间说了什么）
- 增强层：`llm`（LLM 根据 name/description + utterances 做推断、润色、摘要）

主要字段：
- `id`：主键
- `meeting_id`：外键 -> `meetings.id`，且 **unique**（保证一场会议只有一份 context）
- `context_json`：JSON（结构化数据）
- `created_at`

`context_json`（version=2）示例结构（概念）：
```json
{
  "meeting_id": 20,
  "version": 2,
  "meeting_name": "2025-12-18 会议",
  "meeting_description": "寝室舍友在打三角洲",
  "utterances": [
    {
      "message_id": 1,
      "user_id": 3,
      "user_name": "张三",
      "voiceprint_id": 5,
      "start_s": 0.0,
      "end_s": 2.0,
      "text": "..."
    }
  ],
  "llm": {
    "provider": "openai_compat",
    "scene_guess": "...",
    "summary": "...",
    "participants": [],
    "polished_dialogue": [],
    "notes": []
  }
}
```

备注：
- 当你在前端批量改绑 message.user_id 后，后端会重建 `context_json`，确保展示一致。

---

## 5. users（说话人/用户表）

用途：前端概念中的“说话人/用户”。
- 后端会自动创建“未知1/未知2/…”
- 前端也可新建、改名

主要字段：
- `id`：主键
- `name`：显示名
- `created_at`

关系：
- `users.voiceprints` -> `voiceprints`（一对多）

---

## 6. voiceprints（声纹向量表）

用途：保存声纹向量，支持 **一个 user 多个声纹向量**；匹配时对全库向量做余弦搜索，取最大相似度。

主要字段：
- `id`：主键
- `user_id`：外键 -> `users.id`
- `embedding`：JSON（`list[float]`）
- `last_cosine`：最近一次匹配的相似度（可空）
- `created_at`

关系：
- `voiceprints.user` -> `users`

备注：
- 当你批量改绑 message.user_id 时，后端会同步把关联 voiceprint 的 `user_id` 改到新 user，提升未来匹配稳定性。

---

## 7. messages（消息表）

用途：主要存“语音片段 utterance”（每条对应一段时间范围 + 转写文本）。

主要字段：
- `id`：主键
- `meeting_id`：外键 -> `meetings.id`
- `user_id`：外键 -> `users.id`（可空；但 utterance 处理链路通常会写入）
- `voiceprint_id`：外键 -> `voiceprints.id`（可空）
- `start_s` / `end_s`：片段起止时间（秒）
- `role`：历史字段；utterance 通常为 `speaker`
- `content`：该片段 ASR 文本
- `kind`：类型；本项目重构后主要使用 `utterance`（chat 已弃用）
- `created_at`

索引/查询：
- `meeting_id` 上有索引，常见查询是：`GET /meetings/{id}/messages?kind=utterance`，按时间排序返回。

---

## 8. app_state（全局状态表）

用途：存少量全局计数/开关（键值对），用于兼容 SQLite 无序列/无配置中心的场景。

主要字段：
- `key`：主键
- `value`：字符串

当前用途示例：
- `unknown_counter`：用于生成 `未知1/未知2/...` 的自增计数

---

## 9. 与处理链路的对应关系（从上传到落库）

1) `POST /meetings` 上传音频：
- 写入 `audios`（BLOB）
- 写入 `meetings`（name/description/status=processing）

2) 后台处理（pipeline）：
- VAD 分段 -> 生成 segment 文件
- 声纹 -> 生成/匹配 `users`，并写入 `voiceprints`
- ASR -> 写入 `messages(kind=utterance, start_s/end_s/content/user_id/voiceprint_id)`

3) 聚合输出：
- 从 `messages` 构建 `meeting_contexts.context_json`（包含 utterances）
- 调用 LLM（可选）生成 `context_json.llm`
- 最终 `meetings.status=done`

---

## 10. 迁移与兼容说明（SQLite）

本项目为避免你删除旧库，做了轻量自动迁移：启动时检查表列，不存在就 `ALTER TABLE ... ADD COLUMN ...`。

已覆盖的典型变更：
- `messages` 新增：`user_id / voiceprint_id / start_s / end_s`
- `meetings` 新增：`description`

迁移逻辑位置：`backend/app/db.py -> ensure_sqlite_schema()`。
