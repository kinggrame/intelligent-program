from __future__ import annotations

import io
import logging
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.orm.attributes import flag_modified

from .audio_pipeline import process_meeting_audio
from .audio_pipeline import _load_wave_mono, _meeting_temp_dir, _resample_to_16k
from .db import Base, engine, ensure_sqlite_schema, get_session
from .models import Audio, Meeting, MeetingContext, Message, User, Voiceprint
from .schemas import (
    MeetingContextResponse,
    MeetingCreateResponse,
    MeetingDetailResponse,
    MeetingListItem,
    MessageItem,
    MessageUserBulkBindRequest,
    UserCreateRequest,
    UserItem,
    UserUpdateRequest,
    VoiceprintItem,
)



app = FastAPI(title="Meeting Secretary Backend")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("meeting_backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    Base.metadata.create_all(bind=engine)
    ensure_sqlite_schema()


def _run_processing(meeting_id: int) -> None:
    logger.info("[meeting=%s] background processing task start", meeting_id)
    try:
        with get_session() as session:
            process_meeting_audio(session, meeting_id)
        logger.info("[meeting=%s] background processing task done", meeting_id)
    except Exception as e:
        logger.exception("[meeting=%s] background processing task crashed: %s", meeting_id, e)


def _get_meeting_or_404(session, meeting_id: int) -> Meeting:
    meeting = session.get(Meeting, meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return meeting


@app.post("/meetings", response_model=MeetingCreateResponse)
async def create_meeting(
    background_tasks: BackgroundTasks,
    name: str = Form(...),
    description: Optional[str] = Form(None),
    audio: UploadFile = File(...),
):
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio file")

    with get_session() as session:
        audio_row = Audio(filename=audio.filename or "audio.wav", content_type=audio.content_type, data=data)
        session.add(audio_row)
        session.flush()

        meeting = Meeting(name=name, description=description, audio_id=audio_row.id, status="processing")
        session.add(meeting)
        session.flush()

        meeting_id = meeting.id

    background_tasks.add_task(_run_processing, meeting_id)
    return MeetingCreateResponse(meeting_id=meeting_id, status="processing")


@app.get("/meetings", response_model=list[MeetingListItem])
def list_meetings():
    with get_session() as session:
        rows = session.query(Meeting).order_by(Meeting.created_at.desc()).all()
        return [
            MeetingListItem(
                id=m.id,
                name=m.name,
                description=m.description,
                status=m.status,
                error=m.error,
                created_at=m.created_at,
                updated_at=m.updated_at,
            )
            for m in rows
        ]


@app.get("/meetings/{meeting_id}", response_model=MeetingDetailResponse)
def get_meeting(meeting_id: int):
    with get_session() as session:
        m = _get_meeting_or_404(session, meeting_id)
        return MeetingDetailResponse(
            id=m.id,
            name=m.name,
            description=m.description,
            status=m.status,
            error=m.error,
            created_at=m.created_at,
            updated_at=m.updated_at,
            audio_filename=m.audio.filename if m.audio else None,
            audio_content_type=m.audio.content_type if m.audio else None,
            context_ready=bool(m.context and m.context.context_json),
        )


@app.get("/meetings/{meeting_id}/context", response_model=MeetingContextResponse)
def get_meeting_context(meeting_id: int):
    with get_session() as session:
        m = _get_meeting_or_404(session, meeting_id)

        ctx = m.context.context_json if m.context is not None else None
        return MeetingContextResponse(
            meeting_id=m.id,
            name=m.name,
            description=m.description,
            status=m.status,
            error=m.error,
            context_json=ctx,
        )


@app.get("/meetings/{meeting_id}/messages", response_model=list[MessageItem])
def list_messages(
    meeting_id: int,
    limit: int = Query(50, ge=1, le=5000),
    kind: Optional[str] = Query("utterance", description="过滤消息类型，如 utterance"),
):
    with get_session() as session:
        _get_meeting_or_404(session, meeting_id)

        query = session.query(Message).filter(Message.meeting_id == meeting_id).order_by(Message.created_at.asc())
        if kind is not None:
            query = query.filter(Message.kind == kind)

        rows = query.limit(limit).all()
        out: list[MessageItem] = []
        for msg in rows:
            out.append(
                MessageItem(
                    id=msg.id,
                    meeting_id=msg.meeting_id,
                    kind=msg.kind,
                    role=msg.role,
                    content=msg.content,
                    user_id=msg.user_id,
                    user_name=(msg.user.name if msg.user else None),
                    voiceprint_id=msg.voiceprint_id,
                    start_s=msg.start_s,
                    end_s=msg.end_s,
                    created_at=msg.created_at,
                )
            )
        return out


@app.get("/meetings/{meeting_id}/messages/{message_id}/audio")
def get_message_audio_slice(meeting_id: int, message_id: int):
    """返回指定 message 对应的音频切片（WAV）。

    约定：每个 utterance Message 都有 start_s/end_s，且来自同一个 meeting 的完整音频。
    前端可直接用 <audio src=...> 播放。
    """

    with get_session() as session:
        _get_meeting_or_404(session, meeting_id)

        msg = session.get(Message, message_id)
        if msg is None or msg.meeting_id != meeting_id:
            raise HTTPException(status_code=404, detail="Message not found")

        if msg.start_s is None or msg.end_s is None or msg.end_s <= msg.start_s:
            raise HTTPException(status_code=400, detail="Message has no valid start_s/end_s")

        meeting_wav = _meeting_temp_dir(meeting_id) / f"meeting_{meeting_id}.wav"
        if not meeting_wav.exists():
            raise HTTPException(status_code=404, detail="Meeting wav not found on disk")

        y, sr = _load_wave_mono(meeting_wav)
        y16, sr16 = _resample_to_16k(y, sr)

        s_idx = max(0, int(float(msg.start_s) * sr16))
        e_idx = min(len(y16), int(float(msg.end_s) * sr16))
        if e_idx <= s_idx:
            raise HTTPException(status_code=400, detail="Audio slice is empty")

        slice_y = y16[s_idx:e_idx]

        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, slice_y, sr16, format="WAV", subtype="PCM_16")
        buf.seek(0)

        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={"Content-Disposition": f'inline; filename="meeting_{meeting_id}_message_{message_id}.wav"'},
        )


@app.get("/users", response_model=list[UserItem])
def list_users(include_unverified: bool = Query(False, description="是否包含未人工确认(verified=false)的用户")):
    with get_session() as session:
        q = session.query(User)
        if not include_unverified:
            q = q.filter(User.verified.is_(True))
        rows = q.order_by(User.created_at.desc()).all()
        return [UserItem(id=u.id, name=u.name, verified=bool(u.verified), created_at=u.created_at) for u in rows]


@app.post("/users", response_model=UserItem)
def create_user(req: UserCreateRequest):
    with get_session() as session:
        # 前端显式创建/命名的用户，视为已确认
        u = User(name=req.name, verified=True)
        session.add(u)
        session.flush()
        return UserItem(id=u.id, name=u.name, verified=bool(u.verified), created_at=u.created_at)


@app.patch("/users/{user_id}", response_model=UserItem)
def update_user(user_id: int, req: UserUpdateRequest):
    with get_session() as session:
        u = session.get(User, user_id)
        if u is None:
            raise HTTPException(status_code=404, detail="User not found")
        u.name = req.name
        # 只要被前端改过名字，就标记为已确认
        u.verified = True
        session.add(u)
        session.flush()
        return UserItem(id=u.id, name=u.name, verified=bool(u.verified), created_at=u.created_at)


@app.get("/users/{user_id}/voiceprints", response_model=list[VoiceprintItem])
def list_user_voiceprints(user_id: int):
    with get_session() as session:
        u = session.get(User, user_id)
        if u is None:
            raise HTTPException(status_code=404, detail="User not found")
        rows = session.query(Voiceprint).filter(Voiceprint.user_id == user_id).order_by(Voiceprint.created_at.desc()).all()
        return [
            VoiceprintItem(
                id=vp.id,
                user_id=vp.user_id,
                has_embedding=bool(vp.embedding),
                last_cosine=vp.last_cosine,
                created_at=vp.created_at,
            )
            for vp in rows
        ]


@app.put("/meetings/{meeting_id}/messages/users", response_model=list[MessageItem])
def bulk_bind_message_users(meeting_id: int, req: MessageUserBulkBindRequest):
    with get_session() as session:
        m = _get_meeting_or_404(session, meeting_id)

        updated_messages: list[Message] = []
        for item in req.items:
            msg = session.get(Message, item.message_id)
            if msg is None or msg.meeting_id != meeting_id:
                raise HTTPException(status_code=404, detail=f"Message not found: {item.message_id}")

            user = session.get(User, item.user_id)
            if user is None:
                raise HTTPException(status_code=404, detail=f"User not found: {item.user_id}")
            if item.user_name:
                user.name = item.user_name
                session.add(user)

            msg.user_id = user.id
            session.add(msg)

            # 同步 voiceprint 归属（让未来匹配更准）
            if msg.voiceprint_id is not None:
                vp = session.get(Voiceprint, msg.voiceprint_id)
                if vp is not None:
                    vp.user_id = user.id
                    session.add(vp)

            session.flush()
            updated_messages.append(msg)

        # 重新生成并写回 context_json
        ctx_row = m.context
        if ctx_row is None:
            ctx_row = MeetingContext(meeting_id=meeting_id, context_json=None)  # type: ignore[arg-type]
            session.add(ctx_row)
            session.flush()

        msgs = (
            session.query(Message)
            .filter(Message.meeting_id == meeting_id, Message.kind == "utterance")
            .order_by(Message.start_s.asc().nullslast(), Message.id.asc())
            .all()
        )
        ctx = {
            "meeting_id": meeting_id,
            "version": 2,
            "utterances": [
                {
                    "message_id": mm.id,
                    "user_id": mm.user_id,
                    "user_name": (mm.user.name if mm.user else None),
                    "voiceprint_id": mm.voiceprint_id,
                    "start_s": mm.start_s,
                    "end_s": mm.end_s,
                    "text": mm.content,
                }
                for mm in msgs
            ],
        }

        # LLM 结构化增强（默认 stub；若配置 openai_compat 则会调用外部服务）
        try:
            from .llm import enhance_context_json

            ctx = enhance_context_json(
                meeting_name=m.name,
                meeting_description=getattr(m, "description", None),
                context_json=ctx,
            )
        except Exception:
            pass

        ctx_row.context_json = ctx
        flag_modified(ctx_row, "context_json")
        session.add(ctx_row)
        session.flush()

        # 返回更新后的 messages（按请求顺序）
        out: list[MessageItem] = []
        for msg in updated_messages:
            out.append(
                MessageItem(
                    id=msg.id,
                    meeting_id=msg.meeting_id,
                    kind=msg.kind,
                    role=msg.role,
                    content=msg.content,
                    user_id=msg.user_id,
                    user_name=(msg.user.name if msg.user else None),
                    voiceprint_id=msg.voiceprint_id,
                    start_s=msg.start_s,
                    end_s=msg.end_s,
                    created_at=msg.created_at,
                )
            )
        return out



