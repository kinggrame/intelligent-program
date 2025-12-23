"""
测试音频静音检测和分割功能
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from backend.app.audio_pipeline import (
    _load_wave_mono, 
    _resample_to_16k,
    _speechbrain_vad_segments,
    _cut_segments_to_files,
    TEMP_DIR
)

def test_audio_segmentation(audio_path: str):
    """测试音频分割流程"""
    print(f"=" * 80)
    print(f"测试音频文件: {audio_path}")
    print(f"=" * 80)
    
    audio_file = Path(audio_path)
    
    if not audio_file.exists():
        print(f"❌ 错误: 音频文件不存在: {audio_path}")
        return
    
    # 步骤1: 加载音频
    print("\n[步骤1] 加载音频文件...")
    try:
        y, sr = _load_wave_mono(audio_file)
        duration = len(y) / sr
        print(f"✅ 音频加载成功")
        print(f"   采样率: {sr} Hz")
        print(f"   音频长度: {len(y)} 样本点")
        print(f"   音频时长: {duration:.2f} 秒")
    except Exception as e:
        print(f"❌ 加载音频失败: {e}")
        return
    
    # 步骤2: 重采样到16kHz
    print("\n[步骤2] 重采样到16kHz...")
    try:
        y16, sr16 = _resample_to_16k(y, sr)
        print(f"✅ 重采样完成")
        print(f"   新采样率: {sr16} Hz")
        print(f"   新音频长度: {len(y16)} 样本点")
        print(f"   新音频时长: {len(y16)/sr16:.2f} 秒")
    except Exception as e:
        print(f"❌ 重采样失败: {e}")
        return
    
    # 步骤3: VAD静音检测
    print("\n[步骤3] 进行VAD静音检测...")
    print("   (这一步可能需要下载预训练模型，请耐心等待...)")
    try:
        segments = _speechbrain_vad_segments(audio_file)
        print(f"✅ VAD检测完成")
        print(f"   检测到 {len(segments)} 个语音段")
        print(f"\n   语音段详情:")
        for i, (start, end) in enumerate(segments, 1):
            print(f"   - 段 {i}: {start:.2f}s - {end:.2f}s (时长: {end-start:.2f}s)")
    except Exception as e:
        print(f"❌ VAD检测失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 步骤4: 分割音频并保存
    print("\n[步骤4] 分割音频并保存到临时文件...")
    try:
        segment_files = _cut_segments_to_files(audio_file, segments)
        print(f"✅ 音频分割完成")
        print(f"   生成了 {len(segment_files)} 个音频段文件")
        print(f"   临时文件保存在: {TEMP_DIR}")
        print(f"\n   分割文件列表:")
        for i, seg in enumerate(segment_files, 1):
            print(f"   - 段 {i}: {seg.wav_path.name}")
            print(f"     时间: {seg.start_s:.2f}s - {seg.end_s:.2f}s")
            print(f"     路径: {seg.wav_path}")
    except Exception as e:
        print(f"❌ 音频分割失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 80)
    print("✅ 音频分割测试完成!")
    print("=" * 80)
    print(f"\n总结:")
    print(f"  - 原始音频时长: {duration:.2f}秒")
    print(f"  - 检测到语音段: {len(segments)}个")
    print(f"  - 生成分割文件: {len(segment_files)}个")
    print(f"  - 临时文件目录: {TEMP_DIR}")
    
    return segment_files


if __name__ == "__main__":
    # 测试音频文件路径
    audio_path = "/mnt/c/Users/20332/Downloads/diarizationExample.wav"
    
    test_audio_segmentation(audio_path)
