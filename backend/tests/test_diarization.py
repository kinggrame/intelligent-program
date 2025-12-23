"""
说话人日志化测试：使用滑动窗口分割音频，识别多个说话人
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "backend"))

import numpy as np
import soundfile as sf
from backend.app.audio_pipeline import (
    _load_wave_mono, 
    _resample_to_16k,
    _speechbrain_embedding,
    TEMP_DIR
)
from backend.app.utils import cosine_similarity

def sliding_window_split(audio_path: Path, window_sec: float = 3.0, stride_sec: float = 1.5):
    """
    使用滑动窗口分割音频
    
    Args:
        audio_path: 音频文件路径
        window_sec: 窗口大小（秒）
        stride_sec: 步长（秒）
    
    Returns:
        分割的音频段列表
    """
    print(f"\n[滑动窗口分割]")
    print(f"  窗口大小: {window_sec}秒")
    print(f"  步长: {stride_sec}秒")
    
    # 加载音频
    y, sr = _load_wave_mono(audio_path)
    y, sr = _resample_to_16k(y, sr)
    
    total_duration = len(y) / sr
    window_samples = int(window_sec * sr)
    stride_samples = int(stride_sec * sr)
    
    segments = []
    start_idx = 0
    segment_num = 1
    
    while start_idx < len(y):
        end_idx = min(start_idx + window_samples, len(y))
        
        # 只处理足够长的段（至少0.5秒）
        if (end_idx - start_idx) / sr >= 0.5:
            segment_audio = y[start_idx:end_idx]
            start_time = start_idx / sr
            end_time = end_idx / sr
            
            # 保存到临时文件
            seg_path = TEMP_DIR / f"window_{audio_path.stem}_{segment_num:03d}.wav"
            with seg_path.open("wb") as f:
                sf.write(f, segment_audio, sr)
            
            segments.append({
                'num': segment_num,
                'start_s': start_time,
                'end_s': end_time,
                'duration': end_time - start_time,
                'path': seg_path
            })
            segment_num += 1
        
        start_idx += stride_samples
    
    print(f"  ✅ 生成 {len(segments)} 个窗口段")
    return segments


def cluster_speakers(embeddings_data, threshold=0.75):
    """
    基于余弦相似度聚类说话人
    
    Args:
        embeddings_data: [(segment_info, embedding), ...]
        threshold: 相似度阈值
    
    Returns:
        speakers: {speaker_id: [segment_indices]}
    """
    speakers = []  # 每个元素是一个说话人的embedding列表
    segment_to_speaker = {}  # segment_num -> speaker_id
    
    for seg_info, emb in embeddings_data:
        seg_num = seg_info['num']
        matched = False
        
        # 尝试匹配已有说话人
        for speaker_id, speaker_embs in enumerate(speakers):
            # 计算与该说话人所有embedding的平均相似度
            similarities = [cosine_similarity(emb, sp_emb) for sp_emb in speaker_embs]
            avg_sim = np.mean(similarities)
            
            if avg_sim >= threshold:
                speakers[speaker_id].append(emb)
                segment_to_speaker[seg_num] = speaker_id
                matched = True
                break
        
        # 创建新说话人
        if not matched:
            speakers.append([emb])
            segment_to_speaker[seg_num] = len(speakers) - 1
    
    return speakers, segment_to_speaker


def test_speaker_diarization(audio_path: str, window_sec: float = 3.0, stride_sec: float = 1.5):
    """测试说话人日志化"""
    print(f"=" * 80)
    print(f"说话人日志化测试: {audio_path}")
    print(f"=" * 80)
    
    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"❌ 错误: 音频文件不存在")
        return
    
    # 步骤1: 滑动窗口分割
    print("\n【步骤1：滑动窗口分割】")
    segments = sliding_window_split(audio_file, window_sec, stride_sec)
    
    # 步骤2: 提取声纹特征
    print("\n【步骤2：提取声纹特征】")
    print("  (这一步需要下载模型，可能需要一些时间...)")
    
    embeddings_data = []
    for i, seg in enumerate(segments, 1):
        try:
            print(f"  处理窗口 {i}/{len(segments)}: {seg['start_s']:.1f}s-{seg['end_s']:.1f}s", end="")
            emb = _speechbrain_embedding(seg['path'])
            embeddings_data.append((seg, emb))
            print(f" ✅")
        except Exception as e:
            print(f" ❌ {e}")
    
    print(f"\n  ✅ 成功提取 {len(embeddings_data)} 个特征向量 (维度: {len(embeddings_data[0][1]) if embeddings_data else 0})")
    
    # 步骤3: 说话人聚类
    print("\n【步骤3：说话人聚类】")
    thresholds = [0.70, 0.75, 0.80, 0.85]
    
    for threshold in thresholds:
        speakers, seg_to_sp = cluster_speakers(embeddings_data, threshold)
        print(f"\n  阈值 {threshold}: 检测到 {len(speakers)} 个说话人")
        
        # 统计每个说话人的时间段
        speaker_segments = {i: [] for i in range(len(speakers))}
        for seg_info, emb in embeddings_data:
            sp_id = seg_to_sp[seg_info['num']]
            speaker_segments[sp_id].append(seg_info)
        
        for sp_id in range(len(speakers)):
            segs = speaker_segments[sp_id]
            total_time = sum(s['duration'] for s in segs)
            print(f"    说话人 {sp_id+1}: {len(segs)} 个窗口段, 总时长 {total_time:.1f}s")
            # 显示时间轴
            time_ranges = []
            for s in segs:
                time_ranges.append(f"{s['start_s']:.1f}-{s['end_s']:.1f}s")
            print(f"      时间段: {', '.join(time_ranges[:5])}" + ("..." if len(time_ranges) > 5 else ""))
    
    # 使用最优阈值（0.75）进行详细分析
    print("\n【详细结果 (阈值=0.75)】")
    speakers, seg_to_sp = cluster_speakers(embeddings_data, 0.75)
    
    # 构建时间轴
    timeline = []
    for seg_info, emb in embeddings_data:
        sp_id = seg_to_sp[seg_info['num']]
        timeline.append({
            'start': seg_info['start_s'],
            'end': seg_info['end_s'],
            'speaker': sp_id + 1
        })
    
    # 合并连续的同一说话人段
    merged = []
    for item in timeline:
        if merged and merged[-1]['speaker'] == item['speaker'] and abs(merged[-1]['end'] - item['start']) < 0.1:
            merged[-1]['end'] = item['end']
        else:
            merged.append(item.copy())
    
    print(f"\n  合并后的说话人时间轴:")
    for i, seg in enumerate(merged, 1):
        print(f"    {i}. [{seg['start']:6.2f}s - {seg['end']:6.2f}s] 说话人 {seg['speaker']} (时长: {seg['end']-seg['start']:.2f}s)")
    
    print("\n" + "=" * 80)
    print(f"✅ 说话人日志化完成!")
    print(f"  检测到 {len(speakers)} 个不同的说话人")
    print(f"  分割了 {len(merged)} 个连续说话段")
    print("=" * 80)
    
    return {
        'speakers': speakers,
        'timeline': merged,
        'segments': embeddings_data
    }


if __name__ == "__main__":
    audio_path = "/mnt/c/Users/20332/Downloads/diarizationExample.wav"
    
    # 使用3秒窗口，1.5秒步长
    result = test_speaker_diarization(audio_path, window_sec=3.0, stride_sec=1.5)
