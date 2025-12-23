#!/usr/bin/env python3
"""模拟前端的 HTTP 端到端测试（依赖已启动的 FastAPI 服务）。

用法：
  1) 先启动后端：
     PIPELINE_MODE=stub uvicorn backend.app.main:app --reload --port 8000
     # 如需真实管线，去掉 PIPELINE_MODE=stub，但需模型/ffmpeg

  2) 运行本脚本：
     python tests/test_frontend_backend_http.py --base-url http://localhost:8000

流程（v2）：上传音频 -> 轮询处理完成 -> 获取 context/messages -> 新建 user -> 批量改绑 message.user_id -> 再次获取 context 校验。

额外：支持上传真实文件：--audio-path /path/to/meeting.wav
"""

from __future__ import annotations

import argparse
import io
import struct
import sys
import time
import wave
from pathlib import Path

import requests


def make_wav_bytes(duration_s: float = 1.2, sr: int = 16000) -> bytes:
    n = int(duration_s * sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frame = struct.pack("<h", int(32767 * 0.1))
        wf.writeframes(frame * n)
    return buf.getvalue()


def _load_audio_bytes(audio_path: str | None) -> tuple[bytes, str]:
    if not audio_path:
        return make_wav_bytes(), "e2e.wav"

    p = Path(audio_path)
    if not p.exists() or not p.is_file():
        raise SystemExit(f"audio file not found: {audio_path}")
    return p.read_bytes(), p.name


def _print_utterances(ctx: dict) -> None:
    utterances = (ctx or {}).get("utterances", [])
    print("-" * 80)
    print("结构化数据（谁说了什么）")
    print("-" * 80)
    for u in utterances:
        who = u.get("user_name") or (f"user_{u.get('user_id')}" if u.get("user_id") else "未知")
        text = (u.get("text") or "").strip()
        start_s = u.get("start_s")
        end_s = u.get("end_s")
        time_part = ""
        if start_s is not None and end_s is not None:
            time_part = f"[{float(start_s):.2f}-{float(end_s):.2f}] "
        print(f"{time_part}{who}: {text}")


def main(base_url: str, audio_path: str | None, name: str, wait_s: int) -> int:
    print("=" * 80)
    print("模拟前端 HTTP 端到端测试")
    print("=" * 80)

    # 1) 上传会议
    audio_bytes, filename = _load_audio_bytes(audio_path)
    files = {"audio": (filename, audio_bytes, "audio/wav")}
    data = {"name": name}
    sess = requests.Session()
    sess.trust_env = False

    r = sess.post(f"{base_url}/meetings", files=files, data=data, timeout=30)
    r.raise_for_status()
    meeting_id = r.json()["meeting_id"]
    print(f"[1] POST /meetings -> meeting_id={meeting_id}")

    # 2) 轮询状态
    status = None
    last_print = 0.0
    start = time.time()
    detail = None
    while True:
        r = sess.get(f"{base_url}/meetings/{meeting_id}", timeout=10)
        r.raise_for_status()
        detail = r.json()
        status = detail.get("status")

        now = time.time()
        if now - last_print >= 3:
            print(f"[2] GET /meetings/{{id}} -> status={status} (elapsed={int(now-start)}s)")
            last_print = now

        if status in ("done", "failed"):
            break
        if now - start >= wait_s:
            break
        time.sleep(1)

    if status != "done":
        err = (detail or {}).get("error")
        print(f"处理未完成/失败: status={status}, error={err}")
        print("提示：后端仍在处理时，前端应继续显示‘准备中’，并继续轮询 /meetings/{id} 或 /meetings/{id}/context。")
        print("如果你想看到后端是否在干活：请在启动 uvicorn 的终端查看日志（已加入处理进度日志）。")
        return 1

    # 3) 获取 context
    r = sess.get(f"{base_url}/meetings/{meeting_id}/context", timeout=10)
    r.raise_for_status()
    ctx = r.json().get("context_json")
    assert ctx is not None, "context_json 为空"
    utterances = ctx.get("utterances", [])
    print(f"[3] GET /meetings/{{id}}/context -> utterances={len(utterances)}")

    _print_utterances(ctx)

    # 4) 拉取 messages（便于前端渲染/改绑）
    r = sess.get(
        f"{base_url}/meetings/{meeting_id}/messages",
        params={"kind": "utterance", "limit": 200},
        timeout=10,
    )
    r.raise_for_status()
    msg_list = r.json()
    assert msg_list, "messages 列表为空"
    first_mid = msg_list[0]["id"]
    print(f"[4] GET /meetings/{{id}}/messages -> first message_id={first_mid}")

    # 5) 新建 user
    r = sess.post(f"{base_url}/users", json={"name": "前端添加_张三"}, timeout=10)
    r.raise_for_status()
    new_user = r.json()
    new_user_id = new_user["id"]
    print(f"[5] POST /users -> id={new_user_id}")

    # 6) 批量改绑 message.user_id
    r = sess.put(
        f"{base_url}/meetings/{meeting_id}/messages/users",
        json={"items": [{"message_id": first_mid, "user_id": new_user_id, "user_name": "前端添加_张三"}]},
        timeout=10,
    )
    r.raise_for_status()
    updated_list = r.json()
    assert updated_list and updated_list[0]["id"] == first_mid
    print(f"[6] PUT /meetings/{{id}}/messages/users -> user_id={updated_list[0]['user_id']}")

    # 7) 再次获取 context 校验
    r = sess.get(f"{base_url}/meetings/{meeting_id}/context", timeout=10)
    r.raise_for_status()
    ctx2 = r.json().get("context_json")
    u2 = (ctx2 or {}).get("utterances", [])[0]
    assert int(u2.get("user_id")) == new_user_id, "改绑未生效"
    print("[7] 改绑校验通过 ✅")

    _print_utterances(ctx2)

    print("=" * 80)
    print("✅ HTTP 端到端测试完成")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000", help="后端服务地址")
    parser.add_argument(
        "--audio-path",
        default=None,
        help="可选：上传真实音频文件路径（WSL 环境通常形如 /mnt/c/...）。不传则使用脚本生成的短 wav。",
    )
    parser.add_argument("--name", default="E2E HTTP Meeting", help="会议名称")
    parser.add_argument("--wait-seconds", type=int, default=600, help="轮询等待秒数（长音频可能需要更久）")
    args = parser.parse_args()
    sys.exit(main(args.base_url, args.audio_path, args.name, args.wait_seconds))
