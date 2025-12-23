import io
import os
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# 确保在导入 app.* 模块前就指定测试数据库
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

from app.db import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Audio, Meeting, MeetingContext, Message  # noqa: E402

Base.metadata.create_all(bind=engine)


@pytest.fixture(autouse=True)
def _reset_db():
    """在每个用例前清空所有表，保证测试独立。"""
    with SessionLocal() as session:
        for table in reversed(Base.metadata.sorted_tables):
            session.execute(table.delete())
        session.commit()
    yield


def _fake_pipeline(meeting_id: int):
    """跳过真实 SpeechBrain，生成可预测的 context。"""
    with SessionLocal() as session:
        meeting = session.get(Meeting, meeting_id)
        if meeting is None:
            return
        meeting.status = "done"
        context = MeetingContext(
            meeting_id=meeting_id,
            context_json={
                "meeting_id": meeting_id,
                "version": 1,
                "utterances": [
                    {
                        "speaker_id": 1,
                        "speaker_nickname": "测试说话人",
                        "start_s": 0.0,
                        "end_s": 1.0,
                        "text": "这是一条测试转写",
                    }
                ],
            },
        )
        session.add(context)
        session.add(meeting)
        session.commit()


def _wav_bytes(seconds: int = 1, amplitude: float = 0.05) -> bytes:
    frame_count = seconds * 16000
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        frames = [struct.pack("<h", int(32767 * amplitude)) for _ in range(frame_count)]
        wf.writeframes(b"".join(frames))
    return buffer.getvalue()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("app.main._run_processing", lambda meeting_id: _fake_pipeline(meeting_id))
    return TestClient(app)


def _seed_meeting_without_context() -> Meeting:
    with SessionLocal() as session:
        audio = Audio(filename="test.wav", content_type="audio/wav", data=_wav_bytes())
        session.add(audio)
        session.flush()
        meeting = Meeting(name="NoContext", audio_id=audio.id, status="processing")
        session.add(meeting)
        session.commit()
        session.refresh(meeting)
        return meeting


def test_create_meeting_and_detail_flow(client):
    files = {"audio": ("sample.wav", _wav_bytes(), "audio/wav")}
    data = {"name": "API Meeting"}
    resp = client.post("/meetings", data=data, files=files)
    assert resp.status_code == 200
    meeting_id = resp.json()["meeting_id"]

    detail = client.get(f"/meetings/{meeting_id}")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["context_ready"] is True
    assert payload["status"] == "done"

    ctx = client.get(f"/meetings/{meeting_id}/context")
    assert ctx.status_code == 200
    utterances = ctx.json()["context_json"]["utterances"]
    assert utterances[0]["text"] == "这是一条测试转写"


def test_create_meeting_empty_audio_rejected(client):
    files = {"audio": ("empty.wav", b"", "audio/wav")}
    data = {"name": "Empty"}
    resp = client.post("/meetings", data=data, files=files)
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Empty audio file"


def test_chat_requires_ready_context(client):
    meeting = _seed_meeting_without_context()
    resp = client.post(f"/meetings/{meeting.id}/chat", json={"question": "你好?"})
    assert resp.status_code == 409
    assert resp.json()["detail"] == "Meeting context not ready"


def test_messages_endpoint_with_filters(client):
    with SessionLocal() as session:
        audio = Audio(filename="m.wav", content_type="audio/wav", data=_wav_bytes())
        session.add(audio)
        session.flush()
        meeting = Meeting(name="ChatMeeting", audio_id=audio.id, status="done")
        session.add(meeting)
        session.flush()
        msgs = [
            Message(meeting_id=meeting.id, role="user", content="hi", kind="chat"),
            Message(meeting_id=meeting.id, role="assistant", content="hello", kind="chat"),
            Message(meeting_id=meeting.id, role="system", content="transcript", kind="transcript"),
        ]
        session.add_all(msgs)
        session.commit()
        meeting_id = meeting.id

    resp_all = client.get(f"/meetings/{meeting_id}/messages", params={"limit": 10})
    assert resp_all.status_code == 200
    assert len(resp_all.json()) == 3

    resp_chat = client.get(f"/meetings/{meeting_id}/messages", params={"kind": "chat", "limit": 10})
    assert resp_chat.status_code == 200
    assert len(resp_chat.json()) == 2


def test_meeting_not_found_returns_404(client):
    resp = client.get("/meetings/9999")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Meeting not found"

    resp_messages = client.get("/meetings/9999/messages")
    assert resp_messages.status_code == 404