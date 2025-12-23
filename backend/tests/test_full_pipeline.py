"""
全链路测试：包括VAD分割、说话人识别、ASR转写
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "backend"))

import numpy as np
import soundfile as sf

from backend.app.audio_pipeline import (
    _load_wave_mono,
    _resample_to_16k,
    _speechbrain_vad_segments,
    _speechbrain_embedding,
    TEMP_DIR,
)
from backend.app.utils import cosine_similarity

OUTPUT_DIR = Path(__file__).parent / "meeting_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def _write_wav(path: Path, data: np.ndarray, sr: int) -> None:
    with path.open("wb") as f:
        sf.write(f, data, sr)


def _embed_array(audio: np.ndarray, sr: int, tmp_name: str) -> list[float]:
    tmp_path = TEMP_DIR / tmp_name
    _write_wav(tmp_path, audio, sr)
    try:
        return _speechbrain_embedding(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def detect_segments_with_change_points(y: np.ndarray, sr: int, vad_segments: list[tuple[float, float]], window: float = 2.0, stride: float = 0.5, change_threshold: float = 0.45) -> list[tuple[float, float]]:
    """在VAD段内用滑窗声纹相似度下降点做切分。"""
    segments_out: list[tuple[float, float]] = []
    for (vstart, vend) in vad_segments:
        win_starts = np.arange(vstart, max(vend - window, vstart) + 1e-6, stride)
        if len(win_starts) == 0:
            win_starts = np.array([vstart])
        emb_prev: list[float] | None = None
        cut_points: list[float] = []
        for wi, ws in enumerate(win_starts):
            we = min(ws + window, vend)
            s_idx = int(ws * sr)
            e_idx = int(we * sr)
            if e_idx <= s_idx:
                continue
            w_audio = y[s_idx:e_idx]
            emb = _embed_array(w_audio, sr, f"win_{len(segments_out)}_{wi}.wav")
            if emb_prev is not None:
                sim = cosine_similarity(emb_prev, emb)
                if sim < change_threshold:
                    cut_points.append(ws)
            emb_prev = emb

        # 根据切分点生成段落
        last = vstart
        for cp in cut_points:
            if cp > last and cp < vend:
                segments_out.append((last, cp))
                last = cp
        if vend > last:
            segments_out.append((last, vend))

    return segments_out


def cluster_speakers(segments_audio: list[tuple[float, float, list[float]]], threshold: float = 0.50):
    speakers: list[list[list[float]]] = []
    assignments: list[int] = []
    for start, end, emb in segments_audio:
        assigned = False
        for sp_id, sp_emb_list in enumerate(speakers):
            # 与该说话人所有embedding取最大相似度
            sims = [cosine_similarity(emb, e) for e in sp_emb_list]
            if sims and max(sims) >= threshold:
                sp_emb_list.append(emb)
                assignments.append(sp_id)
                assigned = True
                break
        if not assigned:
            speakers.append([emb])
            assignments.append(len(speakers) - 1)
    return assignments, speakers


def test_full_pipeline(audio_path: str):
    """测试完整的音频处理流程：VAD -> 滑窗变点切分 -> 说话人聚类。"""
    print("=" * 80)
    print(f"全链路测试: {audio_path}")
    print("=" * 80)

    audio_file = Path(audio_path)

    if not audio_file.exists():
        print(f"❌ 错误: 音频文件不存在: {audio_path}")
        return

    # ========== 加载与VAD ==========
    print("\n【第一部分：VAD静音检测与分割】")
    print("-" * 80)

    print("\n[1] 加载并重采样音频...")
    y, sr = _load_wave_mono(audio_file)
    y, sr = _resample_to_16k(y, sr)
    duration = len(y) / sr
    print(f"✅ 音频时长: {duration:.2f}秒，采样率: {sr}Hz")

    print("\n[2] VAD静音检测...")
    vad_segments = _speechbrain_vad_segments(audio_file)
    print(f"✅ 检测到 {len(vad_segments)} 个语音段:")
    for i, (start, end) in enumerate(vad_segments, 1):
        print(f"   段{i}: {start:.2f}s - {end:.2f}s (时长: {end-start:.2f}s)")

    # ========== 滑窗声纹变点切分 ==========
    print("\n【第二部分：滑窗声纹切分】")
    print("-" * 80)
    window = 2.0
    stride = 0.5
    change_th = 0.45
    print(f"[3] 滑窗: window={window}s, stride={stride}s, 切换阈值={change_th}")
    cp_segments = detect_segments_with_change_points(y, sr, vad_segments, window=window, stride=stride, change_threshold=change_th)
    print(f"✅ 切分出 {len(cp_segments)} 个片段")
    for i, (s, e) in enumerate(cp_segments, 1):
        print(f"   片段{i}: {s:.2f}s - {e:.2f}s (时长 {e-s:.2f}s)")

    # 为每个片段提取embedding
    # 先合并时长过短的片段（<1.5s）到前一段，减少碎片
    merged_segments: list[tuple[float, float]] = []
    for seg in cp_segments:
        if merged_segments and (seg[1] - seg[0]) < 1.5:
            prev_s, prev_e = merged_segments[-1]
            merged_segments[-1] = (prev_s, seg[1])
        else:
            merged_segments.append(seg)

    seg_audio_with_emb: list[tuple[float, float, list[float]]] = []
    seg_audio_raw: list[tuple[float, float, np.ndarray]] = []
    print("\n[4] 为每个片段提取声纹...")
    for i, (s, e) in enumerate(merged_segments, 1):
        s_idx = int(s * sr)
        e_idx = int(e * sr)
        seg_audio = y[s_idx:e_idx]
        emb = _embed_array(seg_audio, sr, f"segment_{i:03d}.wav")
        seg_audio_with_emb.append((s, e, emb))
        seg_audio_raw.append((s, e, seg_audio))
        print(f"   片段{i}: embedding维度 {len(emb)}")

    # ========== 说话人聚类 ==========
    print("\n【第三部分：说话人聚类】")
    print("-" * 80)
    cluster_th = 0.50
    print(f"[5] 聚类阈值: {cluster_th}")
    assignments, speakers = cluster_speakers(seg_audio_with_emb, threshold=cluster_th)
    print(f"✅ 识别出 {len(speakers)} 个说话人")
    for i, (seg, sp_id) in enumerate(zip(merged_segments, assignments), 1):
        s, e = seg
        print(f"   片段{i}: {s:.2f}-{e:.2f}s -> 说话人{sp_id + 1}")

    # ========== 保存音频与结果 ==========
    print("\n【第四部分：保存输出】")
    print("-" * 80)
    segment_paths = []
    for i, ((s, e, audio), sp_id) in enumerate(zip(seg_audio_raw, assignments), 1):
        fname = f"segment_{i:02d}_speaker_{sp_id + 1}.wav"
        fpath = OUTPUT_DIR / fname
        _write_wav(fpath, audio, sr)
        segment_paths.append(str(fpath))
    print(f"✅ 已保存 {len(segment_paths)} 个片段到 {OUTPUT_DIR}")

    result = {
        "audio_file": Path(audio_path).name,
        "sample_rate": sr,
        "duration_sec": round(duration, 2),
        "segments": [
            {
                "segment_id": i,
                "start_s": round(s, 2),
                "end_s": round(e, 2),
                "duration_s": round(e - s, 2),
                "speaker_id": assignments[i - 1] + 1,
                "audio_file": Path(segment_paths[i - 1]).name,
            }
            for i, (s, e) in enumerate(merged_segments, 1)
        ],
        "speaker_count": len(speakers),
        "output_dir": str(OUTPUT_DIR),
    }

    out_json = OUTPUT_DIR / "test_full_pipeline_result.json"
    with out_json.open("w", encoding="utf-8") as f:
        import json

        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"✅ 结果写入: {out_json}")

    # ========== 汇总 ==========
    print("\n" + "=" * 80)
    print("✅ 流程完成")
    print("=" * 80)
    print(
        f"音频: {audio_file.name}\n"
        f"时长: {duration:.2f}s\n"
        f"VAD段数: {len(vad_segments)}\n"
        f"切分片段: {len(merged_segments)}\n"
        f"聚类说话人: {len(speakers)}\n"
        f"临时目录: {TEMP_DIR}"
    )

    return {
        "vad_segments": vad_segments,
        "cp_segments": cp_segments,
        "assignments": assignments,
        "speakers": speakers,
    }


if __name__ == "__main__":
    audio_path = "/mnt/c/Users/20332/Documents/xwechat_files/wxid_xmfw2nu57inr12_9f6c/msg/file/2025-12/meeting_20251218_171043.wav"
    
    result = test_full_pipeline(audio_path)
