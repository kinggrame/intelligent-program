from __future__ import annotations

import datetime as dt
from typing import Any, Optional

from pydantic import BaseModel, Field


class MeetingCreateResponse(BaseModel):
    meeting_id: int
    status: str


class MeetingListItem(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    status: str
    error: Optional[str] = None
    created_at: dt.datetime
    updated_at: dt.datetime


class MeetingDetailResponse(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    status: str
    error: Optional[str] = None
    created_at: dt.datetime
    updated_at: dt.datetime
    audio_filename: Optional[str] = None
    audio_content_type: Optional[str] = None
    context_ready: bool = False


class MeetingContextResponse(BaseModel):
    meeting_id: int
    name: str
    description: Optional[str] = None
    status: str
    error: Optional[str] = None

    # 后端异步处理完后保存的结构化JSON
    context_json: Optional[dict[str, Any]] = None


class UserItem(BaseModel):
    id: int
    name: str
    verified: bool = False
    created_at: dt.datetime


class UserCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class UserUpdateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class VoiceprintItem(BaseModel):
    id: int
    user_id: int
    has_embedding: bool
    last_cosine: Optional[float] = None
    created_at: dt.datetime


class MessageItem(BaseModel):
    id: int
    meeting_id: int
    kind: str
    role: str
    content: str
    user_id: Optional[int] = None
    user_name: Optional[str] = None
    voiceprint_id: Optional[int] = None
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    created_at: dt.datetime


class MessageUserBindItem(BaseModel):
    message_id: int = Field(ge=1)
    user_id: int = Field(ge=1)
    user_name: Optional[str] = Field(default=None, min_length=1, max_length=255)


class MessageUserBulkBindRequest(BaseModel):
    items: list[MessageUserBindItem] = Field(min_length=1)


class MessageResponse(BaseModel):
    id: int
    meeting_id: int
    role: str
    content: str
    kind: str
    created_at: dt.datetime
