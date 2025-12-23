### speechbrain获取声纹信息
```python
from speechbrain.pretrained import SpeakerRecognition

model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec"
)

embedding = model.encode_file("audio.wav")
```

### 切分不同说话人
```python
from speechbrain.pretrained import VAD

vad = VAD.from_hparams(
    source="speechbrain/vad-crdnn-libriparty",
    savedir="pretrained_models/vad"
)

boundaries = vad.get_speech_segments("audio.wav")
```

说话人分割 + 聚类（需要你自己写）

SpeechBrain 不自带：

“给我一个音频 → 自动输出 Speaker A/B/C”

你需要做的是：

VAD → 切片 → embedding → 聚类


典型流程：

audio.wav
 ├─ segment_1 → emb_1
 ├─ segment_2 → emb_2
 ├─ segment_3 → emb_3
        ↓
   聚类（KMeans / Agglomerative）
        ↓
   Speaker 1 / Speaker 2 / Speaker 3


👉 这是完全可行的，但需要你自己 glue code

---

### 本项目后端（FastAPI）SpeechBrain 全链路说明

当前后端链路使用 SpeechBrain 的开源预训练模型完成：

- VAD：`speechbrain/vad-crdnn-libriparty`
- 声纹/说话人 embedding：`speechbrain/spkrec-ecapa-voxceleb`
- ASR：SpeechBrain 预训练 ASR（通过环境变量配置）

ASR 模型需要你根据目标语言选择合适的模型 `source`。

这里的 `source` **就是 HuggingFace 上的 repo id**（例如 `speechbrain/...`），属于开源预训练模型，会在首次运行时自动下载到本地缓存目录。

- 设置环境变量：`SB_ASR_SOURCE=<huggingface repo id>`

如果不设置，会使用后端代码里的默认值；若默认模型在你环境中不可用/不适合你的语言，请显式设置 `SB_ASR_SOURCE`。

最小运行（Windows PowerShell）：

1. 在项目根目录激活虚拟环境
2. 进入后端目录启动

示例：

- `SB_ASR_SOURCE=speechbrain/<你的ASR模型repo>`
- `python backend\\run.py`

---

### REST API 摘要

| Method | Path | 说明 |
| --- | --- | --- |
| POST | `/meetings` | 表单 `name` + 音频文件 `audio`，创建会议并触发后台处理 |
| GET | `/meetings` | 查询全部会议（列表页） |
| GET | `/meetings/{id}` | 单个会议详情（含状态、音频信息、是否已有结构化 context） |
| GET | `/meetings/{id}/context` | 结构化会议内容（VAD + ASR + 说话人结果） |
| GET | `/meetings/{id}/messages?kind=chat&limit=100` | 查询某会议的消息记录；`kind` 可选过滤 `chat`/`transcript`/自定义 |
| POST | `/meetings/{id}/chat` | 前端只传 question，后端拼接最近5条聊天 + 会议 context 生成回答 |

> 错误状态：`404` = meeting 不存在；`409` = 会议 context 尚未就绪；`400` = 参数/文件错误；`500` = SpeechBrain 链路失败（同时会把会议 `status` 置为 `failed`）。

---

### 前端交互流程（提交给下一位前端同学参考）

1. **进入首页（会议列表）**
    - 调用 `GET /meetings`，展示 `status`（processing/done/failed）。
    - 若需要卡片/弹窗展示详情，可直接请求 `GET /meetings/{id}`。

2. **创建会议 + 录音上传**
    - UX：点击「创建会议」→ 弹出录音面板 → 点击「开始录音」→「结束录音」。
    - 录音文件准备好后，调用 `POST /meetings`，`name` 可由用户输入，`audio` 为本地 WAV/PCM。
    - 响应里立即返回 `meeting_id` 与 `status=processing`，前端需保存该 id。

3. **等待异步处理完成**（两种策略二选一）
    - **轮询**：每 2~3 秒请求 `GET /meetings/{id}/context`，直到 `status=done` 且 `context_json` 非空；若 `status=failed`，展示 `error` 并允许用户重新上传。
    - **阻塞 UI**：上传后禁用交互并显示进度条，直到后台任务完成（仍靠轮询接口得知完成）。

4. **展示结构化内容**
    - 成功后，`context_json` 包含 `utterances` 列表（字段：`speaker_id / speaker_nickname / start_s / end_s / text`）。
    - 前端可将其渲染为时间轴或对话列表；若需要完整上下文，可缓存 `context_json`，后续聊天接口也会使用同一份数据。

5. **查询会话记录 / 消息历史**
    - `GET /meetings/{id}/messages?kind=chat`：展示手动聊天记录。
    - `GET /meetings/{id}/messages?kind=transcript`（预留）：若后续把转写结果也写进 Message 表，可用同一接口展示。

6. **两种交互方式**
    - **直接阅读结构化 JSON**：用户自行浏览 `context_json` 渲染结果。
    - **提问（LLM）**：调用 `POST /meetings/{id}/chat`，只需要 `question`。后端会自动写入 Message 表，前端可随后刷新 `messages` 接口以更新历史。

7. **错误处理建议**
    - 上传前校验录音大小 / 时长；后端若返回 `400 Empty audio file`，提示用户重新录音。
    - `409 Meeting context not ready`：提示用户等待，或在 UI 中禁用提问按钮直到 `context_ready = true`。
    - `500`：展示 error message，并提供「重新上传」操作。

---

### 前端伪代码时间线

```text
onAppLoad -> GET /meetings -> 渲染列表
onCreateMeeting -> 录音 -> POST /meetings -> 保存 meeting_id
while status != done -> GET /meetings/{id}/context (or detail) -> 更新 UI 状态
show context_json -> 支持聊天按钮
onAsk -> POST /meetings/{id}/chat -> push to messages list
messages panel -> GET /meetings/{id}/messages?kind=chat&limit=100
```

---

### SpeechBrain 多人声链路测试

提供了 `backend/tests/speechbrain_diarization_demo.py`，可直接调用整条后端链路对多人声音频做静音分割、说话人匹配与 ASR，并打印说话人数量及 embedding 信息：

```powershell
# 在虚拟环境 + backend 目录下
python tests/speechbrain_diarization_demo.py --audio "C:\Users\20332\Downloads\diarizationExample.wav"
```

脚本会：
- 把指定 WAV 写入数据库并运行 `process_meeting_audio`
- 输出每个切片的说话人、起止时间、转写文本
- 输出检测到的 speaker 列表与对应 embedding 维度