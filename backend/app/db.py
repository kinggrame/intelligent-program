from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import StaticPool


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "app.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def _ensure_sqlite_db_file_exists() -> None:
    """启动时确保 SQLite 文件存在。

    说明：
    - SQLite 在首次连接时通常会自动创建文件。
    - 但如果父目录不存在/权限不足，会导致启动或首次请求时报错。
    - 用户要求：启动时若没有 app.db 就创建一个。
    """

    if not DATABASE_URL.startswith("sqlite"):
        return

    # :memory: 不需要文件
    if DATABASE_URL in {"sqlite:///:memory:", "sqlite://"}:
        return

    try:
        url = make_url(DATABASE_URL)
        db = url.database
    except Exception:
        return

    if not db or db == ":memory:":
        return

    p = Path(db)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.touch()
    except Exception:
        # 这里不强行 raise：让后续 engine/connect 抛出更明确的错误
        return


_ensure_sqlite_db_file_exists()

connect_args: dict[str, object] = {}
engine_kwargs: dict[str, object] = {}

if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False
    if DATABASE_URL == "sqlite:///:memory:":
        engine_kwargs["poolclass"] = StaticPool

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def ensure_sqlite_schema() -> None:
    """轻量 DB 迁移（仅 SQLite）。

    说明：项目迭代过程中新增了 messages.user_id/voiceprint_id/start_s/end_s 等列。
    旧的 app.db 只执行 create_all 不会自动改表，导致后台处理时报：
    "table messages has no column named user_id"。

    这里用 ALTER TABLE ADD COLUMN 做最小迁移，避免要求用户手动删库。
    """

    if not DATABASE_URL.startswith("sqlite"):
        return

    with engine.begin() as conn:
        # users 表：补齐 verified
        user_cols = [
            row[1]
            for row in conn.execute(text("PRAGMA table_info('users')")).fetchall()
        ]
        if user_cols and "verified" not in user_cols:
            conn.exec_driver_sql("ALTER TABLE users ADD COLUMN verified BOOLEAN NOT NULL DEFAULT 0")

        # meetings 表：补齐 description
        meeting_cols = [
            row[1]
            for row in conn.execute(text("PRAGMA table_info('meetings')")).fetchall()
        ]
        if meeting_cols and "description" not in meeting_cols:
            conn.exec_driver_sql("ALTER TABLE meetings ADD COLUMN description TEXT")

        # messages 表可能是旧结构：补齐新列（都设为可空，便于兼容旧数据）
        cols = [
            row[1]
            for row in conn.execute(text("PRAGMA table_info('messages')")).fetchall()
        ]
        if cols:
            if "user_id" not in cols:
                conn.exec_driver_sql("ALTER TABLE messages ADD COLUMN user_id INTEGER")
            if "voiceprint_id" not in cols:
                conn.exec_driver_sql("ALTER TABLE messages ADD COLUMN voiceprint_id INTEGER")
            if "start_s" not in cols:
                conn.exec_driver_sql("ALTER TABLE messages ADD COLUMN start_s FLOAT")
            if "end_s" not in cols:
                conn.exec_driver_sql("ALTER TABLE messages ADD COLUMN end_s FLOAT")


@contextmanager
def get_session():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
