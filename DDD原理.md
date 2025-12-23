# 原理.md

这份文档解释本项目的“大致原理”（不追求论文级严谨，目标是让前后端/联调同学能理解：数据怎么流、哪里做了切分、哪里做了说话人匹配、哪里做了 ASR/LLM、以及前端改绑后如何影响后续识别）。

> 数据库表结构详见 [数据说明.md](./数据说明.md)；接口联调详见 [联调.md](./联调.md)

---

## 1. 总体目标

给一段会议/语音录音，后端异步处理后产出“谁在什么时候说了什么”的结构化结果：

- 每条发言（utterance）对应一个 `Message`：
  - 时间范围：`start_s/end_s`
  - 文本：`content`
  - 说话人：`user_id`（可被前端修改）
  - 声纹向量：`voiceprint_id`
- 最终结构化 JSON 存在 `MeetingContext.context_json`，前端主要渲染这个。

---

## 2. 数据关系（核心约定）

关系是你强调的这一条：

- `Meeting` → 1 条完整录音 `Audio`（DB 中 `audios.data` 存 BLOB；`meeting.audio_id` 外键指向它）
- `Meeting` → N 条 `Message(kind=utterance)`（每条对应一个音频切片）
- “audio-slice”**不单独建表**：它由 `Message` 的 `start_s/end_s` 在完整音频上定义（逻辑切片）

因此：

- “通过某个 meeting 查到多个 audio-slice” = 查出该 meeting 的多条 `Message`（每条 message 1:1 一个 slice）
- “播放某条 slice” = 用 `message_id + start_s/end_s` 从完整音频裁剪

---

## 3. 后端处理流程（异步 pipeline）

入口：前端上传录音后：

1) `POST /meetings` 上传 multipart
- 后端把音频存入 `audios`（BLOB）
- 创建 `meetings`（status=processing）
- 启动后台任务 `process_meeting_audio(meeting_id)`

2) 落盘（便于模型推理/调试/切片播放）
- 后端把 BLOB 落盘到：
  - `meeting/audios/temp/{meeting_id}/meeting_{meeting_id}.wav`

3) 重采样到 16k
- 统一采样率，降低模型/解码差异；并确保后续时间戳与音频一致

4) VAD 切分（静音/有声）
- 目标：把整段音频切成多个“有声片段”，减少 ASR/声纹的无效计算
- 两种实现：
  - speechbrain VAD（在线/依赖模型）
  - energy VAD（离线最小实现，NO_HF/OFFLINE_MODE 时使用）
- energy VAD 还做了“合并短静音间隔”和“过滤太短片段”

5) 写出切片文件
- 对每个 VAD 段写出 wav：`segment_meeting_{id}_XXX.wav`

6) 声纹向量（embedding）+ 说话人匹配
- 对每个切片计算 embedding：
  - online：SpeechBrain ECAPA embedding
  - offline：本地简化 embedding（log-mel 统计特征）
- 匹配策略：遍历库里所有 `Voiceprint.embedding`，对每个 voiceprint 计算余弦相似度，取全局最大值：
  - 若 `best_sim >= threshold`：认为同一说话人 → 复用该 `user_id`
  - 否则：创建新 `User(name=未知X)`
- 注意：当前实现的“合并说话人”指的是：**多个切片归到同一个 user_id**；并不把相邻音频段物理拼接。

7) ASR（转写）
- 当前策略：**每个 audio-slice 都单独跑一次 ASR**，得到文本 `text`，写入 `Message.content`
- ASR 支持两条路径：
  - 默认：本地 Whisper（每段转写；模型只初始化一次）
  - 可选：Web Token API（如果配置了 `ASR_URL` 或 `ASR_BASE_URL`）

8) 落库
- 每个切片产生一条 `Message(kind=utterance)`
- 生成 `context_json(version=2)`，写入 `meeting_contexts.context_json`
- meeting.status 更新为 `done`

9) LLM 增强（可选）
- 可把 meeting.name/meeting.description + utterances 提交给 LLM（Ollama/OpenAI 兼容接口）
- 产出 `context_json.llm`（summary、scene_guess、polished_dialogue 等）
- 即使 LLM 失败（503 等），主流程依旧完成，context_json.utterances 不受影响

---

## 4. “说话人改绑/纠错”如何影响后续识别

前端允许用户在详情页把某条发言从“未知/小亮”改成“张三/小芳”。

接口：`PUT /meetings/{meeting_id}/messages/users`

后端会做两件事：

1) 把 `Message.user_id` 改为用户指定的 `user_id`
2) **同步把这条 Message 对应的 `Voiceprint.user_id` 也改掉**

这样做的效果：
- “用户的纠错”会变成训练数据，未来遇到相似声音，匹配更容易命中新的 user。

现实取舍：
- 如果用户误标，会把那一段 voiceprint 也带偏；这是“人工纠正优先”的产品策略。
- 若未来要更稳，可增加“确认/未确认 voiceprint”或“只在用户确认后写入声纹库”的机制（当前未实现）。

---

## 5. 播放 audio-slice 的原理

前端每条 utterance 都有 `message_id/start_s/end_s`。

播放按钮调用：
- `GET /meetings/{meeting_id}/messages/{message_id}/audio`

后端做：
- 读取 `meeting/audios/temp/{meeting_id}/meeting_{meeting_id}.wav`
- 按 message 的 `start_s/end_s` 在 16k 波形上裁剪
- 返回 `audio/wav`（可直接 `<audio src>` 播放）

---

## 6. 当前“不是 diarization（滑窗/聚类）”的说明

当前方案的关键假设：
- VAD 切出来的每个有声片段里，主要是一个说话人

所以：
- 当前不做“滑动窗口声纹变化点切分/聚类”那种说话人分离
- 说话人区分依赖：每段一个 embedding + 与历史 voiceprints 的余弦匹配

如果未来要支持“一段里多人/频繁插话”的真实 diarization：
- 可以在每个 VAD 段内部再做二次切分（滑窗 embedding → 相似度下降点切分 → 聚类）
- 仍然可以保持 DB 结构不变：最终还是生成更多的 `Message`（1:1 slice）

---

## 7. 关键环境变量（理解用）

- Pipeline：
  - `PIPELINE_MODE=stub|real`
  - `NO_HF=1` 或 `OFFLINE_MODE=1`：离线模式（最小 VAD + 简化 embedding；跳过 SpeechBrain/HF 行为）

- ASR：
  - 默认（不配）：本地 Whisper
  - Web Token ASR：设置其一即可启用
    - `ASR_URL` 或 `ASR_BASE_URL`（可选 `ASR_ENDPOINT=/asr`）
    - 可选：`ASR_API_KEY`、`ASR_TIMEOUT`、`ASR_LANGUAGE`

- LLM 增强（可选）：
  - `LLM_PROVIDER=openai_compat`
  - `LLM_BASE_URL=http://localhost:11434/v1`
  - `LLM_MODEL=llama3:8b-instruct-q8_0`
  - `LLM_API_KEY`（Ollama 通常为空）

---

## 8. 前端轮询（为什么要轮询）

后端处理是异步后台任务：
- 不会主动推送“处理完了”给前端
- 前端最简单可靠的做法：轮询 `GET /meetings/{id}` 的 `status`

建议策略：
- `processing`：每 2s 轮询一次，最多 10 分钟
- `done`：拉 `GET /meetings/{id}/context` 渲染
- `failed`：展示 `error`
