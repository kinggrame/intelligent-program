from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly
import torch
from .models import AppState, Meeting, MeetingContext, Message, User, Voiceprint
from .utils import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _meeting_temp_dir(meeting_id: int) -> Path:
    p = PROJECT_ROOT / "meeting" / "audios" / "temp" / str(meeting_id)
    p.mkdir(parents=True, exist_ok=True)
    return p

PRETRAINED_DIR = Path(__file__).resolve().parent.parent / "pretrained_models"
PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000

logger = logging.getLogger("meeting_pipeline")

_SB_VAD = None
_SB_SPKREC = None
_SB_ASR = None
_SB_ASR_INIT_FAILED: bool = False

_WHISPER_ASR = None
_WHISPER_ASR_INIT_FAILED: bool = False

_ASR_HTTP_SESSION: Optional[requests.Session] = None


def _offline_mode() -> bool:
    v = (os.getenv("NO_HF", "") or os.getenv("OFFLINE_MODE", "")).strip().lower()
    return v in {"1", "true", "yes", "on"}


@dataclass
class Segment:
    start_s: float
    end_s: float
    wav_path: Path


def _write_audio_bytes_to_wav(audio_bytes: bytes, out_path: Path) -> None:
    out_path.write_bytes(audio_bytes)


def _load_wave_mono(path: Path) -> Tuple[np.ndarray, int]:
    with path.open("rb") as f:
        data, sr = sf.read(f, always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), int(sr)


def _resample_to_16k(y: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
    if sr == TARGET_SR:
        return y, sr
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sr}")
    g = int(np.gcd(sr, TARGET_SR))
    up = TARGET_SR // g
    down = sr // g
    y16 = resample_poly(y, up=up, down=down).astype(np.float32)
    return y16, TARGET_SR


def _get_speechbrain_vad():
    global _SB_VAD
    if _SB_VAD is not None:
        return _SB_VAD
    try:
        from speechbrain.pretrained import VAD  # type: ignore

        _SB_VAD = VAD.from_hparams(
            source="speechbrain/vad-crdnn-libriparty",
            savedir=str((PRETRAINED_DIR / "vad").as_posix()),
        )
        return _SB_VAD
    except Exception as e:
        raise RuntimeError(
            "SpeechBrain VAD 初始化失败。请确认已安装 speechbrain/torch/torchaudio，且可下载预训练模型。"
        ) from e


def _speechbrain_vad_segments(wav_path: Path) -> List[Tuple[float, float]]:
    vad = _get_speechbrain_vad()
    boundaries = vad.get_speech_segments(str(wav_path))
    segs = [(float(s), float(e)) for s, e in boundaries.tolist()]
    if not segs:
        # 没检测到speech则按整段处理
        y, sr = _load_wave_mono(wav_path)
        return [(0.0, float(len(y) / max(sr, 1)))]
    return segs


def _energy_vad_segments(
    y: np.ndarray,
    sr: int,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    rms_threshold_ratio: float = 0.08,
    min_speech_s: float = 0.2,
    min_silence_s: float = 0.3,
) -> List[Tuple[float, float]]:
    """不依赖 torchaudio 的最小 VAD：基于 RMS 能量阈值做“有声/静音”切分。

    目标：在环境不稳定时也能跑通链路并打印处理步骤，方便排错。
    """

    if sr <= 0 or y.size == 0:
        return [(0.0, 0.0)]

    frame = max(1, int(sr * frame_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))

    rms = []
    for start in range(0, max(0, len(y) - frame + 1), hop):
        chunk = y[start : start + frame]
        rms.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))
    if not rms:
        return [(0.0, float(len(y) / sr))]

    mx = max(rms)
    thr = mx * float(rms_threshold_ratio)
    speech = np.array([v >= thr for v in rms], dtype=bool)

    # 转成区间（按 frame index）
    segments: list[tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    for i, is_speech in enumerate(speech):
        if is_speech and not in_seg:
            in_seg = True
            seg_s = i
        elif not is_speech and in_seg:
            in_seg = False
            segments.append((seg_s, i))
    if in_seg:
        segments.append((seg_s, len(speech)))

    # 合并短静音间隔
    merged: list[tuple[int, int]] = []
    for s_i, e_i in segments:
        if not merged:
            merged.append((s_i, e_i))
            continue
        prev_s, prev_e = merged[-1]
        gap_s = (s_i - prev_e) * (hop / sr)
        if gap_s <= min_silence_s:
            merged[-1] = (prev_s, e_i)
        else:
            merged.append((s_i, e_i))

    # 过滤过短 speech
    out: list[tuple[float, float]] = []
    for s_i, e_i in merged:
        s = s_i * hop / sr
        e = min(float(len(y) / sr), e_i * hop / sr + frame / sr)
        if e - s >= min_speech_s:
            out.append((float(s), float(e)))

    if not out:
        return [(0.0, float(len(y) / sr))]
    return out


def _cut_segments_to_files(wav_path: Path, segments: List[Tuple[float, float]]) -> List[Segment]:
    y, sr = _load_wave_mono(wav_path)
    y, sr = _resample_to_16k(y, sr)
    out: List[Segment] = []
    for i, (s, e) in enumerate(segments, start=1):
        s_idx = max(0, int(s * sr))
        e_idx = min(len(y), int(e * sr))
        if e_idx <= s_idx:
            continue
        seg = y[s_idx:e_idx]
        out_path = wav_path.parent / f"segment_{wav_path.stem}_{i:03d}.wav"
        with out_path.open("wb") as f:
            sf.write(f, seg, sr, format="WAV", subtype="PCM_16")
        out.append(Segment(start_s=float(s), end_s=float(e), wav_path=out_path))
    if not out:
        out_path = wav_path.parent / f"segment_{wav_path.stem}_001.wav"
        with out_path.open("wb") as f:
            sf.write(f, y, sr, format="WAV", subtype="PCM_16")
        out.append(Segment(start_s=0.0, end_s=len(y) / sr, wav_path=out_path))
    return out


def _get_speechbrain_spkrec():
    global _SB_SPKREC
    if _SB_SPKREC is not None:
        return _SB_SPKREC
    try:
        from speechbrain.pretrained import SpeakerRecognition  # type: ignore

        _SB_SPKREC = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str((PRETRAINED_DIR / "spkrec").as_posix()),
        )
        return _SB_SPKREC
    except Exception as e:
        raise RuntimeError(
            "SpeechBrain SpeakerRecognition 初始化失败。请确认已安装 speechbrain/torch/torchaudio，且可下载预训练模型。"
        ) from e


def _speechbrain_embedding(wav_path: Path) -> List[float]:
    model = _get_speechbrain_spkrec()
    # 避免依赖 torchaudio 解码：用 soundfile 读入并转 torch tensor
    y, sr = _load_wave_mono(wav_path)
    y, sr = _resample_to_16k(y, sr)
    signal = torch.from_numpy(y).float()
    emb = model.encode_batch(signal.unsqueeze(0))
    emb = emb.squeeze().detach().cpu().numpy().astype(np.float32)
    return emb.tolist()


def _simple_embedding(wav_path: Path) -> List[float]:
    """完全本地的“简化声纹”向量（不依赖 HuggingFace/torch 模型）。

    这不是严格意义的 SOTA 声纹模型，但足以支撑：
    - 离线环境的端到端链路
    - 同一说话人片段的粗略相似度匹配
    """

    y, sr = _load_wave_mono(wav_path)
    y, sr = _resample_to_16k(y, sr)
    if y.size == 0:
        return [0.0] * 80

    # 预加重（提升高频）
    y = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float32)

    n_fft = 512
    win = int(0.025 * sr)  # 25ms
    hop = int(0.010 * sr)  # 10ms
    win = max(16, win)
    hop = max(8, hop)

    # 分帧
    n_frames = 1 + max(0, (len(y) - win) // hop)
    if n_frames <= 0:
        n_frames = 1
    frames = np.zeros((n_frames, win), dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        e = s + win
        chunk = y[s:e]
        if chunk.size < win:
            chunk = np.pad(chunk, (0, win - chunk.size))
        frames[i] = chunk

    # 加窗
    window = np.hanning(win).astype(np.float32)
    frames = frames * window

    # 功率谱
    spec = np.fft.rfft(frames, n=n_fft)
    power = (np.abs(spec) ** 2).astype(np.float32)

    # Mel 滤波器组
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_mels = 40
    fmin = 80.0
    fmax = min(7600.0, sr / 2.0)
    mmin = hz_to_mel(fmin)
    mmax = hz_to_mel(fmax)
    m_points = np.linspace(mmin, mmax, n_mels + 2)
    f_points = mel_to_hz(m_points)
    bins = np.floor((n_fft + 1) * f_points / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left = bins[m - 1]
        center = bins[m]
        right = bins[m + 1]
        if right <= left:
            continue
        if center == left:
            center = min(left + 1, right)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)

    mel_energy = power @ fb.T
    mel_energy = np.maximum(mel_energy, 1e-10)
    log_mel = np.log(mel_energy).astype(np.float32)

    # 统计汇聚：均值+标准差 -> 80 维
    mean = log_mel.mean(axis=0)
    std = log_mel.std(axis=0)
    feat = np.concatenate([mean, std], axis=0).astype(np.float32)

    # L2 归一化
    norm = float(np.linalg.norm(feat))
    if norm > 1e-8:
        feat = feat / norm
    return feat.tolist()


def _get_unknown_counter(session) -> int:
    row = session.get(AppState, "unknown_counter")
    if row is None:
        row = AppState(key="unknown_counter", value="0")
        session.add(row)
        session.flush()
    try:
        return int(row.value)
    except Exception:
        return 0


def _bump_unknown_counter(session) -> int:
    row = session.get(AppState, "unknown_counter")
    if row is None:
        row = AppState(key="unknown_counter", value="0")
        session.add(row)
        session.flush()
    current = int(row.value)
    current += 1
    row.value = str(current)
    session.add(row)
    session.flush()
    return current


def _match_or_create_user_by_voiceprints(
    session,
    emb: List[float],
    cosine_threshold: float = 0.78,
) -> tuple[User, Optional[float], Optional[int]]:
    """在所有 voiceprints 中找最大相似度，返回匹配到的 user。

    设计：一个 user 可以有多个 voiceprints；匹配时对该用户所有 voiceprints 做 max。
    """

    best_user: Optional[User] = None
    best_sim: Optional[float] = None
    best_vp_id: Optional[int] = None

    vps: list[Voiceprint] = session.query(Voiceprint).all()
    for vp in vps:
        if not vp.embedding:
            continue
        sim = cosine_similarity(emb, vp.embedding)
        if best_sim is None or sim > best_sim:
            best_sim = float(sim)
            best_user = vp.user
            best_vp_id = vp.id

    if best_user is not None and best_sim is not None and best_sim >= cosine_threshold:
        return best_user, best_sim, best_vp_id

    idx = _bump_unknown_counter(session)
    user = User(name=f"未知{idx}")
    session.add(user)
    session.flush()
    return user, None, None


def _context_from_messages(meeting: Meeting, messages: list[Message]) -> dict:
    utterances = []
    for m in messages:
        if m.kind != "utterance":
            continue
        utterances.append(
            {
                "message_id": m.id,
                "user_id": m.user_id,
                "user_name": (m.user.name if m.user else None),
                "voiceprint_id": m.voiceprint_id,
                "start_s": m.start_s,
                "end_s": m.end_s,
                "text": m.content,
            }
        )
    return {
        "meeting_id": meeting.id,
        "version": 2,
        "utterances": utterances,
    }


def process_meeting_audio(session, meeting_id: int) -> None:
    """核心异步处理：生成并保存会议结构化JSON。"""
    meeting = session.get(Meeting, meeting_id)
    if meeting is None:
        logger.warning("process_meeting_audio: meeting not found: %s", meeting_id)
        return

    try:
        logger.info(
            "[meeting=%s] processing start (PIPELINE_MODE=%s, OFFLINE_MODE=%s)",
            meeting_id,
            os.getenv("PIPELINE_MODE", ""),
            "1" if _offline_mode() else "0",
        )
        if os.getenv("PIPELINE_MODE", "").lower() == "stub":
            _process_meeting_audio_stub(session=session, meeting_id=meeting_id)
            logger.info("[meeting=%s] processing done (stub)", meeting_id)
            return

        # 1) 从BLOB落盘到 meeting/audios/temp/{meeting_id}/
        audio_bytes = meeting.audio.data
        out_dir = _meeting_temp_dir(meeting_id)
        # 注意：SpeechBrain 内部会对输入音频做 fetch/cache，若文件名恒定（如 original.wav）可能出现缓存冲突。
        # 这里用 meeting_id 生成唯一文件名，避免错读到旧缓存文件导致“Failed to decode audio”。
        wav_path = out_dir / f"meeting_{meeting_id}.wav"
        logger.info("[meeting=%s] write original audio -> %s (bytes=%s)", meeting_id, wav_path.as_posix(), len(audio_bytes) if audio_bytes else 0)
        _write_audio_bytes_to_wav(audio_bytes, wav_path)

        # 1.1) 统一重采样到16k（SpeechBrain 多数模型默认16k）
        logger.info("[meeting=%s] resample to 16k start", meeting_id)
        y, sr = _load_wave_mono(wav_path)
        y, sr = _resample_to_16k(y, sr)
        with wav_path.open("wb") as f:
            sf.write(f, y, sr, format="WAV", subtype="PCM_16")
        logger.info("[meeting=%s] resample to 16k done (sr=%s, samples=%s)", meeting_id, sr, len(y))

        # 2) VAD（静音/有声切分）
        logger.info("[meeting=%s] VAD start", meeting_id)
        if _offline_mode():
            segs = _energy_vad_segments(y=y, sr=sr)
            logger.info("[meeting=%s] VAD done (energy/offline): %s segments", meeting_id, len(segs))
        else:
            try:
                segs = _speechbrain_vad_segments(wav_path)
                logger.info("[meeting=%s] VAD done (speechbrain): %s segments", meeting_id, len(segs))
            except Exception as e:
                logger.warning("[meeting=%s] VAD speechbrain failed (%s), fallback to energy VAD", meeting_id, e)
                segs = _energy_vad_segments(y=y, sr=sr)
                logger.info("[meeting=%s] VAD done (energy): %s segments", meeting_id, len(segs))

        # 3) 切片到 meeting temp dir
        segments = _cut_segments_to_files(wav_path, segs)
        logger.info("[meeting=%s] cut segments to files: %s", meeting_id, len(segments))

        # 4) 声纹匹配 user + 创建 voiceprint + 写入 messages
        asr_transcribe = _get_asr_transcriber()
        utterance_messages: list[Message] = []
        for idx, seg in enumerate(segments, start=1):
            logger.info(
                "[meeting=%s] segment %s/%s [%.2f-%.2f] -> %s",
                meeting_id,
                idx,
                len(segments),
                float(seg.start_s),
                float(seg.end_s),
                seg.wav_path.name,
            )
            if _offline_mode():
                emb = _simple_embedding(seg.wav_path)
            else:
                emb = _speechbrain_embedding(seg.wav_path)
            user, sim, matched_vp_id = _match_or_create_user_by_voiceprints(session, emb)
            logger.info(
                "[meeting=%s] matched user_id=%s (sim=%s, voiceprint_id=%s)",
                meeting_id,
                user.id,
                f"{sim:.3f}" if isinstance(sim, float) else None,
                matched_vp_id,
            )

            # 默认策略：一个 user 允许保留多个 voiceprint（更鲁棒）。
            # 同时默认开启“高相似度复用”，避免 voiceprint 随片段数无限膨胀。
            # - 默认阈值：0.95
            # - 可通过 VOICEPRINT_APPEND_MIN_SIM 覆盖
            # - 如需禁用复用：VOICEPRINT_APPEND_MIN_SIM=off/false/0
            append_min_sim_raw = (os.getenv("VOICEPRINT_APPEND_MIN_SIM", "0.95") or "0.95").strip().lower()
            append_min_sim: Optional[float] = None
            if append_min_sim_raw in {"0", "off", "false", "no", "disable", "disabled"}:
                append_min_sim = None
            else:
                try:
                    append_min_sim = float(append_min_sim_raw)
                except Exception:
                    append_min_sim = 0.95

            should_reuse = (
                append_min_sim is not None
                and matched_vp_id is not None
                and isinstance(sim, float)
                and sim >= append_min_sim
            )

            if should_reuse:
                vp_id = matched_vp_id
                logger.info(
                    "[meeting=%s] reuse voiceprint_id=%s (sim=%s >= VOICEPRINT_APPEND_MIN_SIM=%s)",
                    meeting_id,
                    vp_id,
                    f"{sim:.3f}",
                    append_min_sim,
                )
            else:
                vp = Voiceprint(user_id=user.id, embedding=emb, last_cosine=sim)
                session.add(vp)
                session.flush()
                vp_id = vp.id
                logger.info(
                    "[meeting=%s] created voiceprint_id=%s for user_id=%s (matched_vp_id=%s)",
                    meeting_id,
                    vp_id,
                    user.id,
                    matched_vp_id,
                )

            try:
                text = asr_transcribe(seg.wav_path)
            except Exception as e:
                logger.warning("[meeting=%s] ASR failed: %s", meeting_id, e)
                text = ""
            logger.info("[meeting=%s] ASR done (len=%s)", meeting_id, len(text or ""))
            msg = Message(
                meeting_id=meeting_id,
                user_id=user.id,
                voiceprint_id=vp_id,
                start_s=seg.start_s,
                end_s=seg.end_s,
                role="speaker",
                content=text,
                kind="utterance",
            )
            session.add(msg)
            session.flush()
            logger.info("[meeting=%s] created message_id=%s user_id=%s", meeting_id, msg.id, user.id)
            utterance_messages.append(msg)

        # 5) 生成结构化 context_json（utterances）
        context_json = _context_from_messages(meeting=meeting, messages=utterance_messages)
        logger.info("[meeting=%s] build context_json utterances=%s", meeting_id, len(context_json.get("utterances", [])))

        # 5.1) LLM 结构化增强（可选：默认 stub，不依赖 HuggingFace）
        try:
            from .llm import enhance_context_json  # 局部导入，避免循环依赖

            context_json = enhance_context_json(
                meeting_name=meeting.name,
                meeting_description=getattr(meeting, "description", None),
                context_json=context_json,
            )
            logger.info(
                "[meeting=%s] LLM enhance done (provider=%s)",
                meeting_id,
                ((context_json.get("llm") or {}).get("provider") if isinstance(context_json, dict) else None),
            )
        except Exception as e:
            logger.warning("[meeting=%s] LLM enhance failed: %s", meeting_id, e)

        ctx = meeting.context
        if ctx is None:
            ctx = MeetingContext(meeting_id=meeting_id, context_json=context_json)
            session.add(ctx)
        else:
            ctx.context_json = context_json
            session.add(ctx)

        meeting.status = "done"
        meeting.error = None
        session.add(meeting)
        session.flush()
        logger.info("[meeting=%s] processing done (real)", meeting_id)

    except Exception as e:
        # 关键：一旦 flush/DB 操作失败，Session 进入 failed 状态，必须先 rollback 才能继续写入失败状态。
        try:
            session.rollback()
        except Exception:
            pass

        try:
            meeting2 = session.get(Meeting, meeting_id)
            if meeting2 is not None:
                meeting2.status = "failed"
                meeting2.error = str(e)
                session.add(meeting2)
                session.flush()
        except Exception:
            # 如果连失败状态都写不进去，就只能依赖日志排错
            pass

        logger.exception("[meeting=%s] processing failed: %s", meeting_id, e)


def _process_meeting_audio_stub(session, meeting_id: int) -> None:
    """测试专用：不跑VAD/声纹/ASR，直接生成可编辑的context_json。

    目的：端到端接口联调/前端交互测试不依赖大模型下载。
    """
    meeting = session.get(Meeting, meeting_id)
    if meeting is None:
        logger.warning("[meeting=%s] stub: meeting not found", meeting_id)
        return

    rng = np.random.default_rng(seed=meeting_id)

    def _rand_emb() -> list[float]:
        v = rng.normal(size=(192,)).astype(np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        return v.tolist()

    # stub 也走同样的“User/Voiceprint/Message/context_json”路径，确保端到端一致。
    logger.info("[meeting=%s] stub: generating users/voiceprints/messages", meeting_id)

    u1 = User(name="未知A")
    u2 = User(name="未知B")
    session.add(u1)
    session.add(u2)
    session.flush()

    vp1 = Voiceprint(user_id=u1.id, embedding=_rand_emb(), last_cosine=None)
    vp2 = Voiceprint(user_id=u2.id, embedding=_rand_emb(), last_cosine=None)
    session.add(vp1)
    session.add(vp2)
    session.flush()

    m1 = Message(
        meeting_id=meeting_id,
        user_id=u1.id,
        voiceprint_id=vp1.id,
        start_s=0.0,
        end_s=2.0,
        role="speaker",
        content="（stub）你好，我们开始开会。",
        kind="utterance",
    )
    m2 = Message(
        meeting_id=meeting_id,
        user_id=u2.id,
        voiceprint_id=vp2.id,
        start_s=2.0,
        end_s=4.2,
        role="speaker",
        content="（stub）好的，我来记录要点。",
        kind="utterance",
    )
    session.add(m1)
    session.add(m2)
    session.flush()
    logger.info("[meeting=%s] stub: created message_id=%s,%s", meeting_id, m1.id, m2.id)

    context_json = _context_from_messages(meeting=meeting, messages=[m1, m2])
    logger.info("[meeting=%s] stub: build context_json utterances=%s", meeting_id, len(context_json.get("utterances", [])))

    ctx = meeting.context
    if ctx is None:
        ctx = MeetingContext(meeting_id=meeting_id, context_json=context_json)
        session.add(ctx)
    else:
        ctx.context_json = context_json
        session.add(ctx)

    meeting.status = "done"
    meeting.error = None
    session.add(meeting)
    session.flush()
    logger.info("[meeting=%s] stub: done", meeting_id)


def _asr_transcribe(wav_path: Path) -> str:
    """SpeechBrain ASR（开源预训练模型，托管在 HuggingFace）。

    通过环境变量 SB_ASR_SOURCE 指定 HuggingFace repo id。
    """
    global _SB_ASR
    try:
        if _SB_ASR is None:
            import os

            from speechbrain.pretrained import EncoderDecoderASR  # type: ignore

            source = os.getenv("SB_ASR_SOURCE", "speechbrain/asr-wav2vec2-commonvoice-zh-CN")
            _SB_ASR = EncoderDecoderASR.from_hparams(
                source=source,
                savedir=str((PRETRAINED_DIR / "asr").as_posix()),
            )

        # ASR 模型通常要求16k输入；这里保险起见再重采样一次
        y, sr = _load_wave_mono(wav_path)
        y, sr = _resample_to_16k(y, sr)
        with wav_path.open("wb") as f:
            sf.write(f, y, sr)
        return str(_SB_ASR.transcribe_file(str(wav_path))).strip()
    except Exception as e:
        raise RuntimeError(
            "SpeechBrain ASR 失败。请确认：1) 已安装 speechbrain/torch/torchaudio；2) SB_ASR_SOURCE 指向有效的 HuggingFace ASR 模型 repo id（SpeechBrain 格式）。"
        ) from e


def _get_asr_transcriber():
    """返回一个可调用的 transcribe(wav_path)->text。

    目标：
    - SpeechBrain ASR 如果因网络/依赖/模型问题初始化失败，只尝试一次，后续不再每段重试（避免每段卡住）。
    - 若可用，fallback 到 Whisper（可选依赖）。

    ASR 可选模式（环境变量）：
    - 默认：本地 Whisper（不依赖 HuggingFace hub）
    - Web Token API：设置 ASR_BASE_URL/ASR_URL 后启用（或显式 ASR_PROVIDER=http_token）
    - 兼容旧模式：ASR_PROVIDER=auto/speechbrain/whisper
    """

    def _noop(_: Path) -> str:
        return ""

    def _try_init_whisper():
        global _WHISPER_ASR, _WHISPER_ASR_INIT_FAILED
        if _WHISPER_ASR_INIT_FAILED:
            return None

        if _WHISPER_ASR is not None:
            return _WHISPER_ASR

        try:
            import sys
            import whisper  # type: ignore

            model_name = (os.getenv("WHISPER_MODEL", "base") or "base").strip()
            logger.info("Whisper ASR init start (model=%s, python=%s)", model_name, sys.executable)
            _WHISPER_ASR = whisper.load_model(model_name)
            logger.info("Whisper ASR init success (model=%s)", model_name)
            return _WHISPER_ASR
        except Exception as e:
            try:
                import sys

                py = sys.executable
            except Exception:
                py = "<unknown>"
            _WHISPER_ASR_INIT_FAILED = True
            logger.warning("Whisper ASR init failed (python=%s). err=%s", py, e)
            return None

    def _http_token_asr_transcribe(wav_path: Path) -> str:
        """通过 HTTP 调用外部 ASR 服务（token/key 由环境变量提供）。

        约定：
        - ASR_URL=完整URL（优先）
        - 或 ASR_BASE_URL + ASR_ENDPOINT（默认 /asr）拼接
        - 认证：ASR_API_KEY 可选，使用 Authorization: Bearer <key>
        - 返回：JSON，至少包含 text 字段（或 data.text / result.text）
        """

        url = (os.getenv("ASR_URL", "") or "").strip()
        if not url:
            base = (os.getenv("ASR_BASE_URL", "") or "").strip().rstrip("/")
            if not base:
                raise RuntimeError("ASR_BASE_URL/ASR_URL not set")
            endpoint = (os.getenv("ASR_ENDPOINT", "/asr") or "/asr").strip()
            if not endpoint.startswith("/"):
                endpoint = "/" + endpoint
            url = base + endpoint

        timeout_s = int(os.getenv("ASR_TIMEOUT", os.getenv("LLM_TIMEOUT", "120")))
        api_key = (os.getenv("ASR_API_KEY", "") or "").strip()
        language = (os.getenv("ASR_LANGUAGE", "zh") or "zh").strip()

        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        global _ASR_HTTP_SESSION
        if _ASR_HTTP_SESSION is None:
            s = requests.Session()
            s.trust_env = False
            _ASR_HTTP_SESSION = s

        with wav_path.open("rb") as f:
            files = {"audio": (wav_path.name, f, "audio/wav")}
            data = {"language": language}
            resp = _ASR_HTTP_SESSION.post(url, headers=headers, files=files, data=data, timeout=timeout_s)
        resp.raise_for_status()

        # 兼容：服务可能返回纯文本
        ctype = (resp.headers.get("content-type") or "").lower()
        if "application/json" not in ctype:
            return (resp.text or "").strip()

        payload = resp.json()
        if isinstance(payload, dict):
            if isinstance(payload.get("text"), str):
                return payload["text"].strip()
            data_obj = payload.get("data")
            if isinstance(data_obj, dict) and isinstance(data_obj.get("text"), str):
                return data_obj["text"].strip()
            result_obj = payload.get("result")
            if isinstance(result_obj, dict) and isinstance(result_obj.get("text"), str):
                return result_obj["text"].strip()

        raise RuntimeError("ASR http_token: unexpected response format")

    def _resolve_asr_provider() -> str:
        p = (os.getenv("ASR_PROVIDER", "") or "").strip().lower()
        # 用户没显式指定 provider 时：只要配置了 URL/BASE_URL 就认为要走 http_token
        if not p:
            if (os.getenv("ASR_URL", "") or os.getenv("ASR_BASE_URL", "")).strip():
                return "http_token"
            # 默认方案：whisper
            return "whisper"

        aliases = {
            "http": "http_token",
            "http_api": "http_token",
            "web": "http_token",
            "token": "http_token",
            "whisper_local": "whisper",
            "local_whisper": "whisper",
        }
        return aliases.get(p, p)

    # 这里返回的是“有状态”的函数：SpeechBrain 首次失败后会立刻切到 Whisper/空，避免每段都重试。
    def _transcribe(p: Path) -> str:
        global _SB_ASR_INIT_FAILED

        provider = _resolve_asr_provider()

        if provider == "http_token":
            return _http_token_asr_transcribe(p)

        if provider == "whisper":
            whisper_model = _try_init_whisper()
            if whisper_model is None:
                return ""
            language = (os.getenv("ASR_LANGUAGE", "zh") or "zh").strip()
            result = whisper_model.transcribe(str(p), language=language, fp16=False)
            return (result.get("text") or "").strip()

        if provider == "speechbrain":
            return _asr_transcribe(p)

        # 离线模式：完全跳过 SpeechBrain ASR（避免任何 HuggingFace hub 行为）
        if _offline_mode():
            _SB_ASR_INIT_FAILED = True

        # 允许用户显式禁用 SpeechBrain ASR
        if os.getenv("SB_ASR_DISABLE", "").lower() in {"1", "true", "yes"}:
            _SB_ASR_INIT_FAILED = True

        if provider == "auto" and not _SB_ASR_INIT_FAILED:
            try:
                return _asr_transcribe(p)
            except Exception as e:
                _SB_ASR_INIT_FAILED = True
                logger.warning(
                    "SpeechBrain ASR failed once, disable it for this process and fallback. err=%s",
                    e,
                )

        # auto 模式下 fallback 到 Whisper
        whisper_model = _try_init_whisper()
        if whisper_model is None:
            return ""
        language = (os.getenv("ASR_LANGUAGE", "zh") or "zh").strip()
        result = whisper_model.transcribe(str(p), language=language, fp16=False)
        return (result.get("text") or "").strip()

    return _transcribe
