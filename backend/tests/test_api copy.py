#!/usr/bin/env python3
"""
最小化 API 测试脚本：验证后端所有主要端点可用性与 SpeechBrain 链路基本通畅。
"""

import requests
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_health():
    """检查服务是否启动。"""
    print("[1] 检查服务健康状态...")
    try:
        resp = requests.get(f"{BASE_URL}/meetings", timeout=5)
        if resp.status_code == 200:
            print("✓ 服务已启动，/meetings 端点可访问")
            return True
        else:
            print(f"✗ /meetings 返回 {resp.status_code}")
            return False
    except Exception as e:
        print(f"✗ 无法连接到后端服务: {e}")
        return False


def test_meeting_list():
    """获取会议列表。"""
    print("\n[2] 测试 GET /meetings...")
    try:
        resp = requests.get(f"{BASE_URL}/meetings", timeout=5)
        data = resp.json()
        print(f"✓ 返回 {len(data)} 个会议")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


def test_create_dummy_meeting():
    """创建一个虚拟会议（用小的音频文件）。"""
    print("\n[3] 测试 POST /meetings（创建会议）...")
    try:
        # 生成一个很小的 .wav（16kHz, 1秒, 单声道）
        import wave
        import struct
        import io
        
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, 'wb') as f:
            f.setnchannels(1)  # 单声道
            f.setsampwidth(2)  # 16-bit
            f.setframerate(16000)  # 16kHz
            frames = [struct.pack('<h', int(32767 * 0.1)) for _ in range(16000)]
            f.writeframes(b''.join(frames))
        
        wav_data = wav_buf.getvalue()
        print(f"  生成虚拟音频: {len(wav_data)} 字节")
        
        files = {'audio': ('test.wav', wav_data, 'audio/wav')}
        data = {'name': 'Test Meeting'}
        
        resp = requests.post(f"{BASE_URL}/meetings", files=files, data=data, timeout=10)
        if resp.status_code == 200:
            result = resp.json()
            meeting_id = result.get('meeting_id')
            status = result.get('status')
            print(f"✓ 创建成功: meeting_id={meeting_id}, status={status}")
            return meeting_id
        else:
            print(f"✗ 创建失败: {resp.status_code}")
            print(f"  错误: {resp.text}")
            return None
    except Exception as e:
        print(f"✗ 异常: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_meeting_context(meeting_id: int):
    """查询会议上下文。"""
    print(f"\n[4] 测试 GET /meetings/{meeting_id}/context...")
    try:
        resp = requests.get(f"{BASE_URL}/meetings/{meeting_id}/context", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            status = data.get('status')
            context_json = data.get('context_json')
            print(f"✓ 查询成功: status={status}")
            if context_json:
                print(f"  context_json keys: {list(context_json.keys())}")
                utterances = context_json.get('utterances', [])
                print(f"  utterances count: {len(utterances)}")
                if utterances:
                    print(f"  第一条 utterance: {utterances[0]}")
            return True
        else:
            print(f"✗ 查询失败: {resp.status_code}")
            print(f"  {resp.text}")
            return False
    except Exception as e:
        print(f"✗ 异常: {e}")
        return False


def test_chat(meeting_id: int):
    """测试聊天接口。"""
    print(f"\n[5] 测试 POST /meetings/{meeting_id}/chat...")
    try:
        payload = {'question': '会议里说了什么?'}
        resp = requests.post(
            f"{BASE_URL}/meetings/{meeting_id}/chat",
            json=payload,
            timeout=10
        )
        if resp.status_code == 200:
            result = resp.json()
            answer = result.get('answer', '')
            print(f"✓ 聊天成功")
            print(f"  回答: {answer[:100]}...")
            return True
        else:
            print(f"✗ 聊天失败: {resp.status_code}")
            print(f"  {resp.text}")
            return False
    except Exception as e:
        print(f"✗ 异常: {e}")
        return False


def main():
    print("="*60)
    print("FastAPI 后端 + SpeechBrain 链路基本验证")
    print("="*60)
    
    if not test_health():
        print("\n❌ 后端服务未启动或不可访问！")
        return
    
    test_meeting_list()
    
    meeting_id = test_create_dummy_meeting()
    if meeting_id is not None:
        # 等待异步处理完成（可选）
        import time
        print("\n等待音频异步处理（最多 10 秒）...")
        for i in range(10):
            resp = requests.get(f"{BASE_URL}/meetings/{meeting_id}", timeout=5)
            if resp.status_code == 200:
                status = resp.json()[0].get('status') if isinstance(resp.json(), list) else resp.json().get('status')
                if status in ('done', 'failed'):
                    print(f"✓ 处理完成: {status}")
                    break
            time.sleep(1)
        
        test_meeting_context(meeting_id)
        test_chat(meeting_id)
    
    print("\n" + "="*60)
    print("基本验证完成！")
    print("="*60)


if __name__ == '__main__':
    main()
