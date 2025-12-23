# 操作指南（Meeting → Audio → 结构化数据 v2）

本指南描述“前端录音/上传 → 后端异步处理 → 结构化数据落库(app.db) → 前端详情页异步展示 → 前端手动改绑 user_id”的完整链路。

> 说明：当前后端提供两种处理模式：
> - `PIPELINE_MODE=stub`：不跑大模型，快速生成可编辑的结构化数据，适合前后端联调。
> - 非 stub：执行 VAD/分段/声纹/ASR（取决于你环境是否已安装模型依赖）。

---
启动命令
```cmd
服务端（WSL/Linux：一条命令，启动时直接“上传” LLM 的 api_path/api-code）


ollama似乎不太行，会超时,别的还没试过
```bash
conda activate ai_speech_testment && \
cd /mnt/d/智能软件研究课/人工智能任务三/backend && \
LLM_PROVIDER=openai_compat \
LLM_BASE_URL="" \
LLM_API_KEY="" \
LLM_MODEL="" \
LLM_TIMEOUT="180" \
LLM_TEMPERATURE="0.2" \
PIPELINE_MODE=real \
python -m uvicorn app.main:app --reload --port 8000 --log-level info
```

说明：
- 如果你的后端跑在 WSL 而 Ollama 跑在 Windows：`http://localhost:11434` 通常可用；不行就把 `LLM_BASE_URL` 改成 Windows 主机 IP。
- 如果你接的不是 Ollama，而是需要 key 的 OpenAI 兼容服务，把 `LLM_API_KEY` 填成你的 api-code。

补充：如果你环境里设置了 `http_proxy/https_proxy`，`curl http://localhost:11434/...` 可能会被代理转发导致超时。
- 后端请求 LLM 已默认禁用代理（`trust_env=False`），不受影响
- 你手动用 curl 测试时建议：`curl --noproxy '*' http://127.0.0.1:11434/api/tags`

快速测试（验证 Ollama 的 OpenAI 兼容接口可用）：

```bash
curl --noproxy '*' http://127.0.0.1:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3:8b-instruct-q8_0","messages":[{"role":"user","content":"只回答ok"}],"temperature":0}'
```

客户端（上传 + 改名 + 等待 done：一条命令）

# 等待服务端起来
sleep 2

cd /mnt/d/智能软件研究课/人工智能任务三
python tools/upload_and_rename_two_http.py \
  --base-url http://localhost:8000 \
  --audio-path "/mnt/c/Users/20332/Documents/xwechat_files/wxid_xmfw2nu57inr12_9f6c/msg/file/2025-12/meeting_20251218_171043.wav" \
  --name "2025-12-18 会议" \
  --description "寝室舍友在打三角洲" \
  --rename "张三,李四" \
  --wait-seconds 1200
```

说明：
- 这种写法适合临时演示/联调；更推荐“服务端单独开一个终端常驻，客户端脚本另开终端执行”。
- 如果要停止后台 uvicorn：可以用 `lsof -iTCP:8000 -sTCP:LISTEN -nP` 找到 PID 后 `kill`。

## 1. 数据关系（后端存储约定）

- **Meeting**：一次会议
- **Audio**：一次会议对应一个录音（二进制 BLOB 存在 `audios.data`）
- **Message(utterance)**：从音频解析得到的“语音片段消息”，每条对应一个时间段 + 文本
- **User**：前端概念中的“说话人/用户”（可由前端新建/命名）
- **Voiceprint**：声纹向量，一名 User 可以拥有多个 Voiceprint（多向量比单向量更稳）
- **MeetingContext.context_json**：会议结构化 JSON（前端详情页主要读取对象）

落库位置：默认 SQLite 文件为 `backend/data/app.db`。

---

## 1.1 ASR 方案切换（Whisper / Web Token API）

默认：后端使用本地 Whisper 对每个音频切片做转写。

如果你未来想把 ASR 交给 Web 端的 token API（例如你自己的网关 `POST /asr`），无需改代码，只需要配置环境变量：

- `ASR_URL`：完整 ASR 地址（优先），例如 `http://127.0.0.1:9000/asr`
  - 或者：`ASR_BASE_URL` + `ASR_ENDPOINT`（默认 endpoint 为 `/asr`）
- `ASR_API_KEY`：token（可选；会以 `Authorization: Bearer <key>` 发送）
- `ASR_TIMEOUT`：超时秒数（默认 120）
- `ASR_LANGUAGE`：默认 `zh`

只要设置了 `ASR_URL` 或 `ASR_BASE_URL`，后端就会自动改用 http token ASR；否则走默认的本地 Whisper。

## 2. 临时文件目录（后端落盘约定）

当后端开始处理某个 meeting，会把音频与切片落盘到：

- `meeting/audios/temp/{meeting_id}/meeting_{meeting_id}.wav`
- `meeting/audios/temp/{meeting_id}/segment_*.wav`

用途：
- 模型推理与调试（复现某一段的 ASR/声纹）
- 便于未来前端/后端做“定位某段音频”

---

## 3. 结构化数据格式（context_json）

前端主要通过 `GET /meetings/{id}/context` 获取：

```json
{
  "meeting_id": 10,
  "version": 2,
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
  ]
}
```

说明：
- `message_id`：后端 Message 主键；前端做“改绑 user_id”时使用它。
- `user_id/user_name`：可由后端初始猜测，也可由前端改绑修正。
- `voiceprint_id`：该条片段对应的声纹向量 ID；改绑时后端会把 voiceprint 也归属到新 user。

---

## 4. 前端交互流程与 API（必须）

### 4.1 会议列表页

1) 拉取会议列表

- `GET /meetings`
- 响应：`[{id,name,status,error,created_at,updated_at}, ...]`

前端展示：
服务端（推荐：一条命令）

```bash
bash -lc 'source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate ai_speech_testment; cd /mnt/d/智能软件研究课/人工智能任务三/backend; export LLM_PROVIDER=openai_compat; export LLM_BASE_URL="http://localhost:11434/v1"; export LLM_MODEL="llama3:8b-instruct-q8_0"; export LLM_TIMEOUT="180"; export LLM_TEMPERATURE="0.2"; unset PIPELINE_MODE; python -m uvicorn app.main:app --reload --port 8000 --log-level info'
```

说明：
- 如果你的后端跑在 WSL 而 Ollama 跑在 Windows：`http://localhost:11434` 通常可用；不行就把 `LLM_BASE_URL` 改成 Windows 主机 IP。

- Content-Type：`multipart/form-data`
- 表单字段：
  - `name`: 会议名
  - `description`: 会议简介/主题（可选，给 LLM 做推断与整理）
  - `audio`: 录音文件（wav/其他格式均可，后端会落盘并尝试重采样）


客户端（推荐：一条命令，上传 + 改名 + 等待 done）

```bash
bash -lc 'source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate ai_speech_testment; cd /mnt/d/智能软件研究课/人工智能任务三; python tools/upload_and_rename_two_http.py --base-url http://localhost:8000 --audio-path "/mnt/c/Users/20332/Documents/xwechat_files/wxid_xmfw2nu57inr12_9f6c/msg/file/2025-12/meeting_20251218_171043.wav" --name "2025-12-18 会议" --description "寝室舍友在打三角洲" --rename "张三,李四" --wait-seconds 1200'
```
响应示例：

```json
{ "meeting_id": 10, "status": "processing" }
```

2) 前端进入详情页后异步轮询状态

建议轮询 `GET /meetings/{id}`（轻量）或 `GET /meetings/{id}/context`（直接拿数据）。

- 若 `status=processing`：显示“正在准备中…”
- 若 `status=done`：拉取结构化数据并展示
- 若 `status=failed`：展示 `error`


### 4.3 会议详情页（读取结构化数据）

1) 获取结构化 JSON

- `GET /meetings/{id}/context`

2) 获取 utterance 消息列表（用于渲染列表/时间轴）

- `GET /meetings/{id}/messages?kind=utterance&limit=2000`

响应：`MessageItem[]`，字段包含：
- `id, meeting_id, kind, role, content, user_id, user_name, voiceprint_id, start_s, end_s, created_at`

> 前端可以优先使用 context_json.utterances 渲染；也可以用 messages 渲染。二者最终应一致。

---

## 5. 常见问题：LLM enhance 503（Ollama）

如果日志里出现：

`LLM enhance failed: 503 Server Error: Service Unavailable for url: http://localhost:11434/v1/chat/completions`

含义：后端调用 Ollama 的 OpenAI 兼容接口时，服务返回了 503（通常是“服务未就绪/正在加载模型/并发过高/被代理劫持”）。

排查清单：
- 确认 Ollama 在同一台机器上可访问：
  - Windows 本机终端：`ollama ps` / `ollama list`
  - 或直接测：`curl http://localhost:11434/api/tags`
- 如果后端跑在 WSL、Ollama 跑在 Windows：`http://localhost:11434` 通常可用；不行就把 `LLM_BASE_URL` 改成 Windows 主机 IP（WSL 内可通过 `cat /etc/resolv.conf` 看 nameserver）。
- 如果你环境设置了 `http_proxy/https_proxy`：现在后端已默认禁用代理去请求 LLM（避免 503 来自代理/网关）。
- 模型首次加载可能较慢：可以先手动 `ollama run llama3:8b-instruct-q8_0` 让模型热起来，再跑后端。


### 4.4 用户/说话人管理（前端手动新增/命名）

1) 列出全部用户

- `GET /users`

2) 新建用户

- `POST /users`
- body：`{ "name": "张三" }`

3) 修改用户显示名

- `PATCH /users/{user_id}`
- body：`{ "name": "新名字" }`

4) 查看某个用户的声纹库

- `GET /users/{user_id}/voiceprints`


### 4.5 前端批量改绑（把某些片段归属到某个用户）

当用户在详情页中对某些片段选择“归属到张三/李四”等，前端把这些 message_id 组成数组一次性提交：

- `PUT /meetings/{meeting_id}/messages/users`

请求体：

```json
{
  "items": [
    {"message_id": 1, "user_id": 3, "user_name": "张三"},
    {"message_id": 2, "user_id": 3}
  ]
}
```

后端行为：
- 更新 `messages.user_id`
- 同步把对应 `voiceprints.user_id` 改到新 user（用于未来声纹匹配）
- 重新生成并写回 `meeting_contexts.context_json`，确保前端后续读取一致

响应：返回被更新的 `MessageItem[]`。

---

## 5. 状态机与错误码

- `POST /meetings`：立即返回 `processing`
- 后端后台任务完成：
  - 成功：`meetings.status=done`，`meeting_contexts.context_json` 非空
  - 失败：`meetings.status=failed`，`meetings.error` 有错误信息

典型错误：
- `404`：资源不存在（meeting/user/message）
- `409`：context 未准备好（此版本通常 GET context 会返回 `context_json=null`，由前端根据 status 判断）
- `500`：模型依赖/推理失败

---

## 6. 本项目联调/测试（推荐命令）

### 6.1 后端启动

**A. 联调模式（stub，不加载模型）**

```bash
conda activate ai_speech_testment
cd /mnt/d/智能软件研究课/人工智能任务三/backend
PIPELINE_MODE=stub python -m uvicorn app.main:app --reload --port 8000 --log-level info
```

**B. 真实模式（加载模型，跑 VAD/声纹/ASR）**

关键点：只要不是 `PIPELINE_MODE=stub`，就会进入真实处理链路。

```bash
conda activate ai_speech_testment
cd /mnt/d/智能软件研究课/人工智能任务三/backend
unset PIPELINE_MODE
python -m uvicorn app.main:app --reload --port 8000 --log-level info
```

如果你必须显式设置，也可以：

```bash
PIPELINE_MODE=real python -m uvicorn app.main:app --reload --port 8000 --log-level info
```

**真实模式下的模型相关环境变量（可选）**

- `SB_ASR_SOURCE`：SpeechBrain ASR 的 HuggingFace repo id（默认 `speechbrain/asr-wav2vec2-commonvoice-zh-CN`）
- `WHISPER_MODEL`：当 SpeechBrain ASR 不可用时，自动 fallback 的 Whisper 模型名（默认 `base`）

示例：

```bash
export SB_ASR_SOURCE="speechbrain/asr-wav2vec2-commonvoice-zh-CN"
export WHISPER_MODEL="base"
python -m uvicorn app.main:app --reload --port 8000 --log-level info
```

**C. 离线模式（不使用 HuggingFace）**

如果你希望彻底不走 HuggingFace（例如网络不可用/访问受限），可以开启离线模式：

- VAD：使用能量阈值切分（energy VAD）
- 声纹：使用本地“简化音频特征向量”（不加载 SpeechBrain 预训练声纹模型）
- ASR：优先用 Whisper（如果环境已安装 `whisper`），否则文本为空但整条链路可跑通

```bash
conda activate ai_speech_testment
cd /mnt/d/智能软件研究课/人工智能任务三/backend
export NO_HF=1
# 可选：指定 Whisper 模型
export WHISPER_MODEL="base"
python -m uvicorn app.main:app --reload --port 8000 --log-level info
```

### 6.2 端到端（TestClient）

- `python tests/test_frontend_backend_flow.py`

该脚本会：生成 wav bytes → 上传 → 等待 done → 拉取 context/messages → 新建 user → 批量改绑 → 再拉取 context 校验。

---

## 7. 备注：LLM 结构化

当前 `context_json` 的基础结构（utterances）是从 messages 直接映射出来的“可运行最小版本”。

此外，后端会把 `meeting.name` + `meeting.description` + `utterances` 交给 LLM 做“结构化增强”，并写入：

- `context_json.llm`

增强内容示例（字段会随 prompt 迭代）：

- `scene_guess`：根据简介/主题对场景的推断（例如“寝室舍友在打三角洲”）
- `summary`：更有逻辑的摘要
- `participants`：对每个 user 的角色/人设猜测（带证据）
- `polished_dialogue`：对 utterances 做轻度断句/润色（不改变条数）

配置方式：

- `LLM_PROVIDER=stub`：不调用外部模型，生成占位增强结构（默认）
- `LLM_PROVIDER=openai_compat`：调用 OpenAI Chat Completions 兼容接口（可接本地模型服务）

常用环境变量：

- `LLM_BASE_URL`：例如 `http://localhost:8001/v1`
- `LLM_API_KEY`：可选
- `LLM_MODEL`：例如 `gpt-4.1-mini` 或你本地服务的模型名

### 7.2 使用 Ollama（推荐本地，示例：llama3:8b-instruct-q8_0）

如果你在 Windows 上装了 Ollama，并且 `ollama list` 能看到：`llama3:8b-instruct-q8_0`，可以直接让后端走 Ollama 的 OpenAI 兼容接口：

```bash
export LLM_PROVIDER=openai_compat
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3:8b-instruct-q8_0"
export LLM_TIMEOUT="180"
export LLM_TEMPERATURE="0.2"
```

说明：
- Ollama 通常不需要 `LLM_API_KEY`
- 若你的 Ollama 版本不支持 `response_format`，后端会自动降级重试（无需你手动改代码）

### 7.1 推荐系统提示词（LLM 结构化增强）

后端会把如下 JSON 作为输入（含 meeting 名称/简介 + 全量 messages/utterances），并要求 LLM 输出严格 JSON。你也可以在部署时用环境变量覆盖：

- `LLM_ENHANCE_SYSTEM_PROMPT`：覆盖默认系统提示词

默认系统提示词（精简版，便于复制修改）：

```text
你是中文会议整理与内容编辑助手。你会收到一个 JSON 输入，包含：
- meeting_name：会议名称
- meeting_description：会议简介/主题（可能为空；用于推断场景与语境）
- messages：按时间顺序的发言片段列表（每条含 start_s/end_s/user_id/user_name/text，可能口语、错字、夹杂英文、空文本）

目标：把这些杂乱发言整理得更有逻辑、更可读，并基于简介对场景做合理猜测与补全。

强约束（必须遵守）：
1) 只输出严格 JSON（不要 markdown、不要多余解释文字）。
2) 不要杜撰具体事实：不要编造真实人名、地点、具体时间、数字、事件细节。
  允许做‘合理推断’，但必须在 notes 里说明推断依据与不确定性。
3) 必须保留可追溯性：polished_dialogue 的条数必须与输入 messages 条数一致，顺序一致；
  每条 polished_dialogue 必须带回 start_s/end_s/user_name；空文本允许保留空字符串。
4) 只做轻度润色：允许断句、加标点、去口头语、修正明显错别字/重复词；不要改写为完全不同含义。

请输出 JSON，字段固定为：
- scene_guess: string
- summary: string（200~400字）
- participants: array（每项：user_id, user_name, persona_guess, evidence）
- polished_dialogue: array（与 messages 等长；每项：start_s,end_s,user_name,text）
- notes: array

说明：后端当前默认就是“轻量提示词”（更快、更不容易卡住）。如需自定义/更严格约束，请用 `LLM_ENHANCE_SYSTEM_PROMPT` 覆盖。
```

如果你要接入真正的“ASR 后通过 LLM 整理、猜测并生成更符合实际的结构化数据”，建议：
- 后端在完成 ASR 后，把 utterance messages 汇总为 prompt
- 调用 LLM 得到更高层的结构（议题、决策、TODO、发言摘要等）
- 将 LLM 输出与 utterances 一并存入 `MeetingContext.context_json`（例如新增 `summary/todos/topics` 字段）

> 本次重构按你的要求优先打通：落库 + 可读 + 可改绑 + 全链路测试。
