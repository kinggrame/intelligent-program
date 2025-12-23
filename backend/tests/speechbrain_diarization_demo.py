"""SpeechBrain 多人声处理演示：

运行方式（在虚拟环境且 backend 目录下）：

    python tests/speechbrain_diarization_demo.py --audio "C:\\Users\\20332\\Downloads\\diarizationExample.wav"

脚本会调用现有的 `process_meeting_audio` 链路，完成：
1. 静音切分（SpeechBrain VAD）
2. 说话人 embedding / 匹配
3. ASR 转写

最终打印：
- 总段数与每段时间戳
- 检测到的说话人数量
- 每个说话人的昵称、余弦匹配分数、embedding 维度
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from backend.app.audio_pipeline import process_meeting_audio
from backend.app.db import Base, SessionLocal, engine
from backend.app.models import Audio, Meeting, Speaker


def _ensure_db() -> None:
    Base.metadata.create_all(bind=engine)


def _ingest_audio(audio_path: Path) -> int:
    audio_bytes = audio_path.read_bytes()
    if not audio_bytes:
        raise ValueError("音频文件为空，请检查输入路径")

    with SessionLocal() as session:
        audio_row = Audio(filename=audio_path.name, content_type="audio/wav", data=audio_bytes)
        session.add(audio_row)
        session.flush()

        meeting = Meeting(name=f"SpeechBrainDemo:{audio_path.name}", audio_id=audio_row.id, status="processing")
        session.add(meeting)
        session.flush()

        meeting_id = meeting.id
        session.commit()
        return meeting_id


def _summarize_results(meeting_id: int) -> None:
    with SessionLocal() as session:
        meeting = session.get(Meeting, meeting_id)
        if meeting is None:
            raise RuntimeError("无法找到会议记录")
        if meeting.context is None or not meeting.context.context_json:
            raise RuntimeError(f"会议 {meeting_id} 尚未生成 context_json，status={meeting.status}, error={meeting.error}")

        ctx = meeting.context.context_json
        utterances = ctx.get("utterances", [])
        print("==== 结构化结果 ====")
        print(f"总段数: {len(utterances)}")
        for idx, utt in enumerate(utterances, start=1):
            print(
                f"段 {idx:02d}: speaker={utt.get('speaker_nickname')} ({utt.get('speaker_id')}), "
                f"{utt.get('start_s'):.2f}s -> {utt.get('end_s'):.2f}s, 文本={utt.get('text')}"
            )

        # 汇总说话人
        speakers = session.query(Speaker).order_by(Speaker.id.asc()).all()
        print("\n==== 说话人统计 ====")
        print(f"检测到 {len(speakers)} 位说话人")
        for sp in speakers:
            emb = sp.embedding or []
            print(
                f"Speaker #{sp.id} | 昵称={sp.nickname} | last_cosine={sp.last_cosine} | embedding_dim={len(emb)}"
            )

        print("\n完整 context_json: ")
        print(json.dumps(ctx, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="SpeechBrain 多人声处理测试")
    parser.add_argument(
        "--audio",
        type=Path,
        default=Path(r"C:\Users\20332\Downloads\diarizationExample.wav"),
        help="待测试的多人声 WAV 文件路径",
    )
    args = parser.parse_args()

    audio_path = args.audio
    if not audio_path.exists():
        raise FileNotFoundError(f"找不到音频文件: {audio_path}")

    _ensure_db()
    meeting_id = _ingest_audio(audio_path)
    print(f"已写入会议 meeting_id={meeting_id}")

    with SessionLocal() as session:
        process_meeting_audio(session, meeting_id)
        session.commit()
    print("SpeechBrain 处理完成。")

    _summarize_results(meeting_id)


if __name__ == "__main__":
    main()
