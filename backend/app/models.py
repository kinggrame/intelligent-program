from __future__ import annotations

import datetime as dt
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Float,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class Audio(Base):
    __tablename__ = "audios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)

    meeting: Mapped["Meeting"] = relationship(back_populates="audio", uselist=False)


class Meeting(Base):
    __tablename__ = "meetings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255))

    # 会议简介/主题（用于 LLM 结构化增强）
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    audio_id: Mapped[int] = mapped_column(ForeignKey("audios.id"), index=True)
    status: Mapped[str] = mapped_column(String(30), default="processing")
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow
    )

    audio: Mapped[Audio] = relationship(back_populates="meeting")
    context: Mapped[Optional["MeetingContext"]] = relationship(back_populates="meeting", uselist=False)
    messages: Mapped[list["Message"]] = relationship(back_populates="meeting")


class MeetingContext(Base):
    __tablename__ = "meeting_contexts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"), unique=True, index=True)

    # 你确认“可以是json，然后后端处理完的json直接保存起来”
    context_json: Mapped[dict] = mapped_column(JSON)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)

    meeting: Mapped[Meeting] = relationship(back_populates="context")


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255))
    # verified=True 表示该用户已由前端/人工确认（例如被改过名字），可作为“候选角色”返回给前端下拉框。
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)

    voiceprints: Mapped[list["Voiceprint"]] = relationship(back_populates="user")


class Voiceprint(Base):
    __tablename__ = "voiceprints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)

    # 声纹向量（JSON 存 list[float]）
    embedding: Mapped[list[float]] = mapped_column(JSON)
    last_cosine: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)

    user: Mapped[User] = relationship(back_populates="voiceprints")


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"), index=True)

    # 该条转写/片段对应的用户（前端可改绑）
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), index=True, nullable=True)
    voiceprint_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("voiceprints.id"), index=True, nullable=True
    )

    start_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    end_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # 对话角色（历史遗留字段）。本项目重构后：utterance 使用 role="speaker"。
    role: Mapped[str] = mapped_column(String(30))
    content: Mapped[str] = mapped_column(Text)

    # 区分：utterance(转写片段) / chat(已弃用)
    kind: Mapped[str] = mapped_column(String(30), default="utterance")

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)

    meeting: Mapped[Meeting] = relationship(back_populates="messages")

    user: Mapped[Optional[User]] = relationship()
    voiceprint: Mapped[Optional[Voiceprint]] = relationship()


class AppState(Base):
    __tablename__ = "app_state"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(String(500))

    __table_args__ = (UniqueConstraint("key", name="uq_app_state_key"),)
