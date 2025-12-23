#!/usr/bin/env python3
"""上传音频到后端并打印“谁说了什么”的结构化结果（HTTP版）。

用法：
  python tools/show_meeting_context_http.py \
    --base-url http://localhost:8000 \
    --audio-path /mnt/c/Users/20332/Documents/.../meeting.wav \
    --name "12/18 会议"

说明：
- 需要你已启动后端（建议先用 PIPELINE_MODE=stub 联调）。
- 脚本会：上传 -> 轮询 done -> GET context -> 按行打印 utterances。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests


def _print_utterances(ctx: dict) -> None:
    utterances = (ctx or {}).get("utterances", [])
    for u in utterances:
        who = u.get("user_name") or (f"user_{u.get('user_id')}" if u.get("user_id") else "未知")
        text = (u.get("text") or "").strip()
        start_s = u.get("start_s")
        end_s = u.get("end_s")
        time_part = ""
        if start_s is not None and end_s is not None:
            time_part = f"[{float(start_s):.2f}-{float(end_s):.2f}] "
        print(f"{time_part}{who}: {text}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--audio-path", required=True)
    ap.add_argument("--name", default="Meeting")
    args = ap.parse_args()

    p = Path(args.audio_path)
    if not p.exists() or not p.is_file():
        print(f"audio file not found: {args.audio_path}")
        return 2

    sess = requests.Session()
    sess.trust_env = False

    r = sess.post(
        f"{args.base_url}/meetings",
        data={"name": args.name},
        files={"audio": (p.name, p.read_bytes(), "audio/wav")},
        timeout=60,
    )
    r.raise_for_status()
    meeting_id = r.json()["meeting_id"]
    print(f"meeting_id={meeting_id}")

    for _ in range(120):
        d = sess.get(f"{args.base_url}/meetings/{meeting_id}", timeout=10).json()
        if d.get("status") in ("done", "failed"):
            if d.get("status") == "failed":
                print(f"failed: {d.get('error')}")
                return 1
            break
        time.sleep(1)

    r = sess.get(f"{args.base_url}/meetings/{meeting_id}/context", timeout=10)
    r.raise_for_status()
    ctx = r.json().get("context_json")
    if not ctx:
        print("context_json is empty")
        return 1

    _print_utterances(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
