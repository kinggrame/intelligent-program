"""
智能说话人分割：基于声纹变化检测说话人切换点
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "backend"))

import numpy as np
import soundfile as sf
import json
from backend.app.audio_pipeline import (
    _load_wave_mono, 
    _resample_to_16k,
    _speechbrain_embedding,
    TEMP_DIR
)
from backend.app.utils import cosine_similarity

# 创建输出目录
OUTPUT_DIR = Path(__file__).parent / "diarization_output"
OUTPUT_DIR.mkdir(exist_ok=True)

def detect_speaker_changes(audio_path: Path, window_sec: float = 2.0, stride_sec: float = 0.5, threshold: float = 0.75):
    """
    检测说话人切换点
    
    工作原理：
    1. 用小窗口滑动提取声纹
    2. 比较相邻窗口的相似度
    3. 相似度突然下降 = 说话人切换
    """
    print(f"\n[步骤1：声纹变化检测]")
    print(f"  窗口: {window_sec}s, 步长: {stride_sec}s")
    
    # 加载音频
    y, sr = _load_wave_mono(audio_path)
    y, sr = _resample_to_16k(y, sr)
    total_duration = len(y) / sr
    
    window_samples = int(window_sec * sr)
    stride_samples = int(stride_sec * sr)
    
    # 提取所有窗口的声纹
    print(f"  提取窗口声纹特征...")
    embeddings = []
    timestamps = []
    
    start_idx = 0
    while start_idx + window_samples <= len(y):
        end_idx = start_idx + window_samples
        segment = y[start_idx:end_idx]
        start_time = start_idx / sr
        
        # 保存临时文件
        temp_path = TEMP_DIR / f"temp_window_{len(embeddings)}.wav"
        with temp_path.open("wb") as f:
            sf.write(f, segment, sr)
        
        # 提取声纹
        emb = _speechbrain_embedding(temp_path)
        embeddings.append(emb)
        timestamps.append(start_time)
        temp_path.unlink()  # 删除临时文件
        
        start_idx += stride_samples
    
    print(f"  ✅ 提取了 {len(embeddings)} 个窗口")
    
    # 计算相邻窗口的相似度
    print(f"\n[步骤2：检测切换点]")
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = cosine_similarity(embeddings[i], embeddings[i+1])
        similarities.append(sim)
    
    # 找切换点的时间位置（相似度低于阈值）
    change_time_points = [0.0]  # 起始时间
    for i, sim in enumerate(similarities):
        if sim < threshold:
            # 切换点在两个窗口之间，取中间时间
            change_time = (timestamps[i] + timestamps[i+1]) / 2.0
            change_time_points.append(change_time)
    change_time_points.append(total_duration)  # 结束时间
    
    # 去重并排序
    change_time_points = sorted(list(set(change_time_points)))
    
    print(f"  相似度阈值: {threshold}")
    print(f"  检测到 {len(change_time_points)} 个切换点")
    print(f"  形成 {len(change_time_points)-1} 个不重叠的说话段")
    
    # 构建不重叠的说话段
    segments = []
    for i in range(len(change_time_points) - 1):
        start_time = change_time_points[i]
        end_time = change_time_points[i + 1]
        
        # 为这个时间段提取声纹（从原始音频）
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        if end_sample - start_sample < sr * 0.5:  # 跳过太短的段（<0.5秒）
            continue
            
        segment_audio = y[start_sample:end_sample]
        
        # 保存临时文件并提取声纹
        temp_path = TEMP_DIR / f"temp_segment_{i}.wav"
        with temp_path.open("wb") as f:
            sf.write(f, segment_audio, sr)
        
        emb = _speechbrain_embedding(temp_path)
        temp_path.unlink()  # 删除临时文件
        
        segments.append({
            'start': start_time,
            'end': end_time,
            'embedding': emb,
            'duration': end_time - start_time
        })
    
    return segments, embeddings, timestamps, similarities


def cluster_segments(segments, threshold: float = 0.75):
    """
    将说话段按声纹聚类成说话人
    """
    print(f"\n[步骤3：说话人聚类]")
    
    speakers = []  # 每个说话人的平均声纹
    seg_to_speaker = []  # 每个段对应的说话人ID
    
    print(f"  聚类阈值: {threshold}")
    print(f"\n  段间相似度分析:")
    
    for i, seg in enumerate(segments):
        emb = seg['embedding']
        matched = False
        best_match = None
        best_sim = 0.0
        
        # 尝试匹配现有说话人
        for sp_id, sp_emb in enumerate(speakers):
            sim = cosine_similarity(emb, sp_emb)
            if sim > best_sim:
                best_sim = sim
                best_match = sp_id
            
            if sim >= threshold:
                # 更新说话人的平均声纹
                speakers[sp_id] = np.mean([speakers[sp_id], emb], axis=0).tolist()
                seg_to_speaker.append(sp_id)
                matched = True
                print(f"    段{i+1}({seg['start']:.1f}s-{seg['end']:.1f}s) -> 说话人{sp_id+1} (相似度: {sim:.3f})")
                break
        
        if not matched:
            # 新说话人
            speakers.append(emb)
            seg_to_speaker.append(len(speakers) - 1)
            if best_match is not None:
                print(f"    段{i+1}({seg['start']:.1f}s-{seg['end']:.1f}s) -> 新说话人{len(speakers)} (最高相似度: {best_sim:.3f} < {threshold})")
            else:
                print(f"    段{i+1}({seg['start']:.1f}s-{seg['end']:.1f}s) -> 新说话人{len(speakers)} (首个段)")
    
    print(f"\n  ✅ 识别出 {len(speakers)} 个说话人")
    
    return speakers, seg_to_speaker


def test_smart_diarization(audio_path: str):
    """智能说话人分割测试"""
    print("=" * 80)
    print(f"智能说话人分割测试")
    print("=" * 80)
    
    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"❌ 文件不存在: {audio_path}")
        return
    
    # 清空输出目录
    for f in OUTPUT_DIR.glob("*"):
        if f.is_file():
            f.unlink()
    
    # 步骤1: 检测说话人切换点
    import time
    start_time = time.time()
    
    print("\n【参数设置】窗口2s, 步长0.5s, 切换阈值0.55")
    segments, embeddings, timestamps, similarities = detect_speaker_changes(
        audio_file, 
        window_sec=2.0,  # 2秒窗口
        stride_sec=0.5,  # 0.5秒步长
        threshold=0.55   # 切换阈值
    )
    
    extraction_time = time.time() - start_time
    print(f"\n  ⏱️  声纹提取耗时: {extraction_time:.2f}秒")
    
    print(f"\n  检测到的说话段:")
    for i, seg in enumerate(segments, 1):
        print(f"    段{i}: {seg['start']:.2f}s - {seg['end']:.2f}s (时长: {seg['duration']:.2f}s)")
    
    # 显示相似度变化
    print(f"\n  相邻窗口相似度变化:")
    for i, sim in enumerate(similarities[:20]):  # 只显示前20个
        marker = " ⚠️ 切换!" if sim < 0.65 else ""
        print(f"    窗口{i}->{i+1}: {sim:.3f}{marker}")
    if len(similarities) > 20:
        print(f"    ... (还有{len(similarities)-20}个)")
    
    # 步骤2: 尝试不同的聚类阈值
    print("\n" + "="*80)
    print("测试不同的聚类阈值:")
    print("="*80)
    
    for cluster_threshold in [0.55, 0.60, 0.65]:
        print(f"\n{'='*80}")
        print(f"聚类阈值 = {cluster_threshold}")
        print(f"{'='*80}")
        speakers, seg_to_speaker = cluster_segments(segments, threshold=cluster_threshold)
        
        # 验证结果
        speaker_segments = {i: [] for i in range(len(speakers))}
        for i, sp_id in enumerate(seg_to_speaker):
            speaker_segments[sp_id].append(segments[i])
        
        print(f"\n  验证结果:")
        for sp_id in range(len(speakers)):
            segs = speaker_segments[sp_id]
            time_ranges = [f"{s['start']:.1f}-{s['end']:.1f}s" for s in segs]
            print(f"    说话人{sp_id+1}: {time_ranges}")
    
    # 使用最优阈值
    print(f"\n{'='*80}")
    print("使用最优阈值 0.60 进行最终处理")
    print(f"{'='*80}")
    speakers, seg_to_speaker = cluster_segments(segments, threshold=0.60)
    
    # ========== 新增：保存音频文件和向量 ==========
    print(f"\n[步骤4：保存结果]")
    
    # 加载原始音频
    y_full, sr_full = _load_wave_mono(audio_file)
    y_full, sr_full = _resample_to_16k(y_full, sr_full)
    
    # 为每个说话段保存音频
    segment_files = []
    for i, seg in enumerate(segments, 1):
        sp_id = seg_to_speaker[i-1]
        start_sample = int(seg['start'] * sr_full)
        end_sample = int(seg['end'] * sr_full)
        
        audio_segment = y_full[start_sample:end_sample]
        
        # 保存音频文件
        seg_file = OUTPUT_DIR / f"segment_{i:02d}_speaker_{sp_id+1}.wav"
        with seg_file.open("wb") as f:
            sf.write(f, audio_segment, sr_full)
        segment_files.append(seg_file)
    
    print(f"  ✅ 保存了 {len(segment_files)} 个说话段音频文件")
    
    # 保存说话人的embedding向量
    speaker_data = {}
    for sp_id in range(len(speakers)):
        speaker_data[f"speaker_{sp_id+1}"] = {
            "embedding": speakers[sp_id],
            "embedding_dim": len(speakers[sp_id])
        }
    
    embedding_file = OUTPUT_DIR / "speaker_embeddings.json"
    with embedding_file.open("w", encoding="utf-8") as f:
        json.dump(speaker_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ 保存说话人向量到: {embedding_file.name}")
    
    # 保存完整的分割结果
    result_data = {
        "audio_file": str(audio_file),
        "total_speakers": len(speakers),
        "total_segments": len(segments),
        "segments": []
    }
    
    for i, seg in enumerate(segments, 1):
        sp_id = seg_to_speaker[i-1]
        result_data["segments"].append({
            "segment_id": i,
            "speaker_id": sp_id + 1,
            "start_time": seg['start'],
            "end_time": seg['end'],
            "duration": seg['duration'],
            "audio_file": f"segment_{i:02d}_speaker_{sp_id+1}.wav"
        })
    
    result_file = OUTPUT_DIR / "diarization_result.json"
    with result_file.open("w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ 保存完整结果到: {result_file.name}")
    
    # 统计每个说话人的时间
    speaker_stats = {i: {'segments': [], 'total_time': 0, 'audio_files': []} for i in range(len(speakers))}
    for i, seg in enumerate(segments):
        sp_id = seg_to_speaker[i]
        speaker_stats[sp_id]['segments'].append(seg)
        speaker_stats[sp_id]['total_time'] += seg['duration']
        speaker_stats[sp_id]['audio_files'].append(segment_files[i].name)
    
    print(f"\n  每个说话人的详细信息:")
    for sp_id in range(len(speakers)):
        stats = speaker_stats[sp_id]
        print(f"\n    说话人 {sp_id+1}:")
        print(f"      总时长: {stats['total_time']:.2f}s")
        print(f"      出现次数: {len(stats['segments'])}次")
        print(f"      向量维度: {len(speakers[sp_id])}")
        print(f"      音频文件: {', '.join(stats['audio_files'])}")
        print(f"      时间段:")
        for seg in stats['segments']:
            print(f"        - {seg['start']:.2f}s - {seg['end']:.2f}s ({seg['duration']:.2f}s)")
    
    total_time = time.time() - start_time
    
    # 估算45分钟音频的处理时间
    audio_duration = timestamps[-1] + 1.0 if timestamps else 42
    time_per_second = total_time / audio_duration
    estimated_45min = time_per_second * 2700  # 45分钟 = 2700秒
    
    print("\n" + "=" * 80)
    print(f"✅ 完成!")
    print(f"  - 说话人数量: {len(speakers)}")
    print(f"  - 说话段数量: {len(segments)}")
    print(f"  - 输出目录: {OUTPUT_DIR}")
    print(f"\n  生成的文件:")
    print(f"    - {len(segment_files)} 个音频文件 (segment_XX_speaker_X.wav)")
    print(f"    - 1 个向量文件 (speaker_embeddings.json)")
    print(f"    - 1 个结果文件 (diarization_result.json)")
    print(f"\n⏱️  性能估算:")
    print(f"    - 当前音频: {audio_duration:.1f}秒 -> 处理耗时 {total_time:.2f}秒")
    print(f"    - 处理速度: {time_per_second:.2f}秒/秒音频")
    print(f"    - 预估45分钟会议: {estimated_45min/60:.1f}分钟 ({estimated_45min:.0f}秒)")
    print("=" * 80)
    
    return segments, speakers, seg_to_speaker


if __name__ == "__main__":
    audio_path = "/mnt/c/Users/20332/Downloads/diarizationExample.wav"
    test_smart_diarization(audio_path)
