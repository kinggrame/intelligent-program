#!/usr/bin/env python3
"""端到端联调脚本：模拟前端 -> 后端 的完整交互流程（重构后版本）。

特点：
- 走HTTP（FastAPI TestClient），等价于前端调用
- 默认启用 PIPELINE_MODE=stub，避免下载/运行大模型
- 覆盖：上传meeting -> 轮询done -> 获取context/messages -> 新建user -> 批量改绑message.user_id -> 再次获取校验

运行：
    conda activate ai_speech_testment
    cd /mnt/d/智能软件研究课/人工智能任务三
    python tests/test_frontend_backend_flow.py
"""

from __future__ import annotations

import io
import os
import struct
import sys
import time
import wave
from pathlib import Path


def _make_wav_bytes(duration_s: float = 1.0, sr: int = 16000) -> bytes:
    n = int(duration_s * sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        # 简单正弦/方波都行，这里用常量幅值，确保有非零音频
        frame = struct.pack("<h", int(32767 * 0.1))
        wf.writeframes(frame * n)
    return buf.getvalue()


def main() -> int:
    root = Path(__file__).resolve().parents[1]

    # 关键：在导入后端模块前设置环境变量（engine/app会在import时读取）
    os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
    os.environ.setdefault("PIPELINE_MODE", "stub")

    # 让 Python 能 import backend/app
    backend_dir = root / "backend"
    sys.path.insert(0, str(backend_dir))

    from fastapi.testclient import TestClient  # noqa: WPS433

    from app.main import app  # noqa: WPS433

    print("=" * 80)
    print("E2E：模拟前端 -> 后端 交互全流程（stub pipeline, v2）")
    print("=" * 80)

    with TestClient(app) as client:
        # 1) 上传会议
        wav_bytes = _make_wav_bytes(duration_s=1.2)
        resp = client.post(
            "/meetings",
            data={"name": "E2E Test Meeting"},
            files={"audio": ("e2e.wav", wav_bytes, "audio/wav")},
        )
        assert resp.status_code == 200, resp.text
        meeting_id = resp.json()["meeting_id"]
        print(f"[1] POST /meetings -> meeting_id={meeting_id}")

        # 2) 等待处理完成（stub通常秒级）
        status = None
        for _ in range(30):
            r = client.get(f"/meetings/{meeting_id}")
            assert r.status_code == 200, r.text
            status = r.json()["status"]
            if status in ("done", "failed"):
                break
            time.sleep(0.1)
        print(f"[2] GET /meetings/{{id}} -> status={status}")
        assert status == "done", r.json()

        # 3) 获取context
        r = client.get(f"/meetings/{meeting_id}/context")
        assert r.status_code == 200, r.text
        ctx = r.json()["context_json"]
        assert ctx is not None
        utterances = ctx.get("utterances", [])
        print(f"[3] GET /meetings/{{id}}/context -> utterances={len(utterances)}")
        assert len(utterances) >= 2

        # 4) 拉取 messages（utterance 列表，便于前端渲染）
        r = client.get(f"/meetings/{meeting_id}/messages", params={"kind": "utterance", "limit": 100})
        assert r.status_code == 200, r.text
        msg_list = r.json()
        assert msg_list, "messages 列表为空"
        first_msg = msg_list[0]
        first_msg_id = first_msg["id"]
        print(f"[4] GET /meetings/{{id}}/messages -> first message_id={first_msg_id}")

        # 5) 新建一个 user（模拟前端：手动添加/命名说话人）
        r = client.post("/users", json={"name": "张三"})
        assert r.status_code == 200, r.text
        new_user = r.json()
        new_user_id = new_user["id"]
        print(f"[5] POST /users -> id={new_user_id}, name={new_user['name']}")

        # 6) 批量改绑某条 message 到新 user（模拟：下拉选择已有 user）
        r = client.put(
            f"/meetings/{meeting_id}/messages/users",
            json={"items": [{"message_id": first_msg_id, "user_id": new_user_id, "user_name": "张三"}]},
        )
        assert r.status_code == 200, r.text
        updated_list = r.json()
        assert updated_list and updated_list[0]["id"] == first_msg_id
        updated = updated_list[0]
        print(f"[6] PUT /meetings/{{id}}/messages/users -> message_id={updated['id']}, user_id={updated['user_id']}, user_name={updated['user_name']}")
        assert updated["user_id"] == new_user_id

        # 7) 再拉一遍context验证已生效
        r = client.get(f"/meetings/{meeting_id}/context")
        assert r.status_code == 200, r.text
        ctx2 = r.json()["context_json"]
        u2 = ctx2["utterances"][0]
        assert int(u2.get("message_id")) == first_msg_id
        assert int(u2.get("user_id")) == new_user_id
        assert str(u2.get("user_name")) == "张三"
        print("[7] GET /meetings/{id}/context -> 改绑结果已写回context_json ✅")

    print("=" * 80)
    print("✅ E2E联调脚本执行成功")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
