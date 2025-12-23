"""
完整的会议音频处理流程测试：
1. 说话人分割（声纹变化检测）
2. ASR语音转写
3. 生成结构化会议数据
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "backend"))

import json
import time
import numpy as np
import soundfile as sf
from backend.app.audio_pipeline import (
    _load_wave_mono, 
    _resample_to_16k,
    _speechbrain_embedding,
    TEMP_DIR,
    PRETRAINED_DIR
)
from backend.app.utils import cosine_similarity

OUTPUT_DIR = Path(__file__).parent / "meeting_output"
OUTPUT_DIR.mkdir(exist_ok=True)

def detect_speaker_changes(audio_path: Path, window_sec: float = 2.0, stride_sec: float = 0.5, threshold: float = 0.55):
    """检测说话人切换点"""
    print(f"\n[步骤1：说话人分割]")
    print(f"  窗口: {window_sec}s, 步长: {stride_sec}s, 切换阈值: {threshold}")
    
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
        
        temp_path = TEMP_DIR / f"temp_window_{len(embeddings)}.wav"
        with temp_path.open("wb") as f:
            sf.write(f, segment, sr)
        
        emb = _speechbrain_embedding(temp_path)
        embeddings.append(emb)
        timestamps.append(start_time)
        temp_path.unlink()
        
        start_idx += stride_samples
    
    print(f"  ✅ 提取了 {len(embeddings)} 个窗口")
    
    # 计算相邻窗口的相似度
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = cosine_similarity(embeddings[i], embeddings[i+1])
        similarities.append(sim)
    
    # 找切换点
    change_time_points = [0.0]
    for i, sim in enumerate(similarities):
        if sim < threshold:
            change_time = (timestamps[i] + timestamps[i+1]) / 2.0
            change_time_points.append(change_time)
    change_time_points.append(total_duration)
    
    change_time_points = sorted(list(set(change_time_points)))
    
    print(f"  检测到 {len(change_time_points)} 个切换点")
    print(f"  形成 {len(change_time_points)-1} 个说话段")
    
    # 构建不重叠的说话段
    segments = []
    for i in range(len(change_time_points) - 1):
        start_time = change_time_points[i]
        end_time = change_time_points[i + 1]
        
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        if end_sample - start_sample < sr * 0.5:
            continue
            
        segment_audio = y[start_sample:end_sample]
        
        temp_path = TEMP_DIR / f"temp_segment_{i}.wav"
        with temp_path.open("wb") as f:
            sf.write(f, segment_audio, sr)
        
        emb = _speechbrain_embedding(temp_path)
        temp_path.unlink()
        
        segments.append({
            'start': start_time,
            'end': end_time,
            'embedding': emb,
            'duration': end_time - start_time,
            'audio': segment_audio
        })
    
    return segments, y, sr


def cluster_speakers(segments, threshold: float = 0.60):
    """聚类说话人"""
    print(f"\n[步骤2：说话人聚类]")
    print(f"  聚类阈值: {threshold}")
    
    speakers = []
    seg_to_speaker = []
    
    for i, seg in enumerate(segments):
        emb = seg['embedding']
        matched = False
        best_sim = 0.0
        
        for sp_id, sp_emb in enumerate(speakers):
            sim = cosine_similarity(emb, sp_emb)
            if sim > best_sim:
                best_sim = sim
            
            if sim >= threshold:
                speakers[sp_id] = np.mean([speakers[sp_id], emb], axis=0).tolist()
                seg_to_speaker.append(sp_id)
                matched = True
                print(f"    段{i+1}({seg['start']:.1f}s-{seg['end']:.1f}s) -> 说话人{sp_id+1} (相似度: {sim:.3f})")
                break
        
        if not matched:
            speakers.append(emb)
            seg_to_speaker.append(len(speakers) - 1)
            print(f"    段{i+1}({seg['start']:.1f}s-{seg['end']:.1f}s) -> 新说话人{len(speakers)}")
    
    print(f"  ✅ 识别出 {len(speakers)} 个说话人")
    
    return speakers, seg_to_speaker


def asr_transcribe(segments, sr):
    """ASR语音转写 - 使用OpenAI Whisper"""
    print(f"\n[步骤3：ASR语音转写]")
    print(f"  正在加载Whisper模型...")
    
    try:
        import whisper
        
        # 使用Whisper base模型（中文支持）
        # 可选: tiny, base, small, medium, large
        asr_model = whisper.load_model("base")
        print(f"  ✅ Whisper模型加载成功 (base)")
        
        transcriptions = []
        for i, seg in enumerate(segments, 1):
            print(f"  转写段{i}/{len(segments)}: {seg['start']:.1f}s-{seg['end']:.1f}s", end="")
            
            # 保存临时文件
            temp_path = TEMP_DIR / f"asr_segment_{i}.wav"
            with temp_path.open("wb") as f:
                sf.write(f, seg['audio'], sr)
            
            try:
                # Whisper转写，language='zh'指定中文
                result = asr_model.transcribe(
                    str(temp_path),
                    language='zh',
                    task='transcribe'
                )
                text = result['text'].strip()
                transcriptions.append(text)
                print(f" -> {text}")
            except Exception as e:
                print(f" -> [转写失败: {e}]")
                transcriptions.append("[转写失败]")
            finally:
                temp_path.unlink()
        
        print(f"  ✅ 完成 {len(transcriptions)} 个段的转写")
        return transcriptions
        
    except Exception as e:
        print(f"  ❌ Whisper模型加载失败: {e}")
        print(f"  使用占位文本...")
        return [f"[段{i+1}音频内容]" for i in range(len(segments))]


def generate_meeting_data(segments, seg_to_speaker, transcriptions, speakers, audio_path):
    """生成结构化会议数据"""
    print(f"\n[步骤4：生成结构化数据]")
    
    # 保存每个段的音频文件
    segment_files = []
    for i, seg in enumerate(segments, 1):
        sp_id = seg_to_speaker[i-1]
        seg_file = OUTPUT_DIR / f"segment_{i:02d}_speaker_{sp_id+1}.wav"
        
        with seg_file.open("wb") as f:
            sf.write(f, seg['audio'], 16000)
        segment_files.append(seg_file.name)
    
    print(f"  ✅ 保存了 {len(segment_files)} 个音频段")
    
    # 构建utterances
    utterances = []
    for i, (seg, sp_id, text) in enumerate(zip(segments, seg_to_speaker, transcriptions), 1):
        utterances.append({
            "segment_id": i,
            "speaker_id": sp_id + 1,
            "speaker_nickname": f"说话人{sp_id + 1}",
            "start_s": round(seg['start'], 2),
            "end_s": round(seg['end'], 2),
            "duration": round(seg['duration'], 2),
            "text": text,
            "audio_file": segment_files[i-1]
        })
    
    # 统计说话人信息
    speaker_stats = []
    for sp_id in range(len(speakers)):
        sp_utterances = [u for u in utterances if u['speaker_id'] == sp_id + 1]
        total_duration = sum(u['duration'] for u in sp_utterances)
        
        speaker_stats.append({
            "speaker_id": sp_id + 1,
            "speaker_nickname": f"说话人{sp_id + 1}",
            "utterance_count": len(sp_utterances),
            "total_duration": round(total_duration, 2),
            "embedding_dimension": len(speakers[sp_id]),
            "time_ranges": [f"{u['start_s']:.1f}-{u['end_s']:.1f}s" for u in sp_utterances]
        })
    
    # 完整的会议数据
    meeting_data = {
        "audio_file": audio_path.name,
        "version": 1,
        "speaker_count": len(speakers),
        "segment_count": len(segments),
        "speakers": speaker_stats,
        "utterances": utterances
    }
    
    # 保存JSON
    json_file = OUTPUT_DIR / "meeting_result.json"
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(meeting_data, f, ensure_ascii=False, indent=2)
    
    print(f"  ✅ 保存结构化数据到: {json_file}")
    
    # 保存声纹向量
    embeddings_data = {
        f"speaker_{sp_id+1}": {
            "embedding": speakers[sp_id],
            "dimension": len(speakers[sp_id])
        }
        for sp_id in range(len(speakers))
    }
    
    emb_file = OUTPUT_DIR / "speaker_embeddings.json"
    with emb_file.open("w", encoding="utf-8") as f:
        json.dump(embeddings_data, f, ensure_ascii=False, indent=2)
    
    print(f"  ✅ 保存声纹向量到: {emb_file}")
    
    return meeting_data


def test_full_pipeline(audio_path: str):
    """完整流程测试"""
    print("=" * 80)
    print("完整会议音频处理流程")
    print("=" * 80)
    
    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"❌ 文件不存在: {audio_path}")
        return
    
    start_time = time.time()
    
    # 步骤1: 说话人分割
    segments, y_full, sr_full = detect_speaker_changes(
        audio_file,
        window_sec=2.0,
        stride_sec=0.5,
        threshold=0.55
    )
    
    # 步骤2: 说话人聚类
    speakers, seg_to_speaker = cluster_speakers(segments, threshold=0.60)
    
    # 步骤3: ASR转写
    transcriptions = asr_transcribe(segments, sr_full)
    
    # 步骤4: 生成结构化数据
    meeting_data = generate_meeting_data(
        segments, 
        seg_to_speaker, 
        transcriptions, 
        speakers,
        audio_file
    )
    
    total_time = time.time() - start_time
    
    # 打印结果摘要
    print("\n" + "=" * 80)
    print("✅ 完整流程处理完成!")
    print("=" * 80)
    
    print(f"\n会议摘要:")
    print(f"  - 音频文件: {audio_file.name}")
    print(f"  - 说话人数: {len(speakers)}")
    print(f"  - 语音段数: {len(segments)}")
    print(f"  - 处理时间: {total_time:.1f}秒")
    
    print(f"\n说话人详情:")
    for sp in meeting_data['speakers']:
        print(f"  {sp['speaker_nickname']}:")
        print(f"    - 发言次数: {sp['utterance_count']}次")
        print(f"    - 总时长: {sp['total_duration']}秒")
        print(f"    - 时间段: {', '.join(sp['time_ranges'])}")
    
    print(f"\n发言内容:")
    for utt in meeting_data['utterances']:
        print(f"  [{utt['start_s']:.1f}s-{utt['end_s']:.1f}s] {utt['speaker_nickname']}: {utt['text']}")
    
    print(f"\n输出文件:")
    print(f"  - 结构化数据: {OUTPUT_DIR}/meeting_result.json")
    print(f"  - 声纹向量: {OUTPUT_DIR}/speaker_embeddings.json")
    print(f"  - 音频段: {len(segments)} 个文件在 {OUTPUT_DIR}/")
    
    print("=" * 80)
    
    return meeting_data


if __name__ == "__main__":
    audio_path = "/mnt/c/Users/20332/Documents/xwechat_files/wxid_xmfw2nu57inr12_9f6c/msg/file/2025-12/meeting_20251218_171043.wav"
    test_full_pipeline(audio_path)
