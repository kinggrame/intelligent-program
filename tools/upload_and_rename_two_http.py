#!/usr/bin/env python3
"""上传真实会议音频，并把前两位“未知人”改名为指定名字（HTTP版）。

用途：你要的测试：上传指定 wav -> 等待后端处理完成 -> 把未知人1/2 改成 张三/李四 -> 打印结构化“谁说了什么”。

注意：
- 如果后端以 PIPELINE_MODE=stub 启动，那么无论上传什么音频，都会返回 stub 的两句话（用于联调）。
  若要得到真实 ASR 文本，请不要设置 PIPELINE_MODE=stub。

用法：
  python tools/upload_and_rename_two_http.py \
    --base-url http://localhost:8000 \
    --audio-path "/mnt/c/.../meeting.wav" \
    --name "2025-12-18 会议" \
        --description "寝室舍友在打三角洲" \
    --rename "张三,李四" \
    --wait-seconds 1200
"""

from __future__ import annotations

import argparse
import time
from collections import OrderedDict
from pathlib import Path

import requests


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--audio-path", required=True)
    ap.add_argument("--name", default="Meeting")
    ap.add_argument("--description", default="", help="会议简介/主题（可选，给 LLM 做推断与整理）")
    ap.add_argument("--rename", default="张三,李四", help="两个名字，用逗号分隔，例如 张三,李四")
    ap.add_argument("--wait-seconds", type=int, default=1200)
    args = ap.parse_args()

    audio_path = Path(args.audio_path)
    if not audio_path.exists() or not audio_path.is_file():
        raise SystemExit(f"audio file not found: {args.audio_path}")

    n1, n2 = [s.strip() for s in args.rename.split(",", 1)]

    sess = requests.Session()
    sess.trust_env = False

    # 1) 上传
    r = sess.post(
        f"{args.base_url}/meetings",
        data={"name": args.name, "description": (args.description or "").strip()},
        files={"audio": (audio_path.name, audio_path.read_bytes(), "audio/wav")},
        timeout=120,
    )
    r.raise_for_status()
    meeting_id = r.json()["meeting_id"]
    print(f"meeting_id={meeting_id}")

    # 2) 等待处理
    start = time.time()
    status = None
    detail = None
    while True:
        r = sess.get(f"{args.base_url}/meetings/{meeting_id}", timeout=10)
        r.raise_for_status()
        detail = r.json()
        status = detail.get("status")
        if status in ("done", "failed"):
            break
        if time.time() - start >= args.wait_seconds:
            break
        time.sleep(2)

    if status != "done":
        raise SystemExit(f"meeting not done: status={status}, error={(detail or {}).get('error')}")

    # 3) 拉 context（改名前）
    r = sess.get(f"{args.base_url}/meetings/{meeting_id}/context", timeout=30)
    r.raise_for_status()
    ctx = r.json().get("context_json") or {}
    _print_utterances(ctx)

    # 4) 拉 messages，按出现顺序选前两个 user_id
    r = sess.get(
        f"{args.base_url}/meetings/{meeting_id}/messages",
        params={"kind": "utterance", "limit": 2000},
        timeout=30,
    )
    r.raise_for_status()
    msgs = r.json()
    if not msgs:
        raise SystemExit("no utterance messages")

    seen: "OrderedDict[int, None]" = OrderedDict()
    for m in msgs:
        uid = m.get("user_id")
        if isinstance(uid, int):
            seen.setdefault(uid, None)
    user_ids = list(seen.keys())
    if len(user_ids) < 2:
        raise SystemExit(f"need at least 2 distinct users, got: {user_ids}")

    u1, u2 = user_ids[0], user_ids[1]
    print(f"rename user_id {u1}->{n1}, {u2}->{n2}")

    # 5) 更新 user 名称（PATCH）
    sess.patch(f"{args.base_url}/users/{u1}", json={"name": n1}, timeout=30).raise_for_status()
    sess.patch(f"{args.base_url}/users/{u2}", json={"name": n2}, timeout=30).raise_for_status()

    # 6) 触发 context_json 重建：对本 meeting 全量提交 message_id->user_id（同 id），并带上 user_name
    items = []
    for m in msgs:
        mid = m.get("id")
        uid = m.get("user_id")
        if not isinstance(mid, int) or not isinstance(uid, int):
            continue
        item = {"message_id": mid, "user_id": uid}
        if uid == u1:
            item["user_name"] = n1
        elif uid == u2:
            item["user_name"] = n2
        items.append(item)

    r = sess.put(
        f"{args.base_url}/meetings/{meeting_id}/messages/users",
        json={"items": items},
        timeout=60,
    )
    r.raise_for_status()

    # 7) 拉 context（改名后）
    r = sess.get(f"{args.base_url}/meetings/{meeting_id}/context", timeout=30)
    r.raise_for_status()
    ctx2 = r.json().get("context_json") or {}
    _print_utterances(ctx2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
