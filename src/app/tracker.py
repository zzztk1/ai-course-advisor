from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

from .config import load_settings
from .schemas import (
    AdminConversationItem,
    AdminFeedbackItem,
    AdminIntentBucket,
    AdminLeadCaptureItem,
    RecentConversationItem,
    RetrievalDocument,
    RetrievalTraceResponse,
)

FEEDBACK_CATEGORY_KEYWORDS = {
    "agent_ux": ["界面", "语音", "卡顿", "识别", "慢", "体验", "回答风格", "听不清", "播报"],
    "course": ["课程", "价格", "试听", "老师", "排课", "退费", "班型", "提分"],
}


class DataTracker:
    def __init__(self, db_path: str | Path | None = None):
        settings = load_settings()
        self.db_path = Path(db_path) if db_path else settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @staticmethod
    def new_conversation_id() -> str:
        return f"conv_{uuid4().hex[:12]}"

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _column_exists(connection: sqlite3.Connection, table_name: str, column_name: str) -> bool:
        rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        return any(row[1] == column_name for row in rows)

    def _add_column_if_missing(
        self,
        connection: sqlite3.Connection,
        table_name: str,
        column_name: str,
        column_definition: str,
    ) -> None:
        if not self._column_exists(connection, table_name, column_name):
            connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_definition}")

    def _init_db(self) -> None:
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    input_mode TEXT NOT NULL,
                    user_question TEXT NOT NULL,
                    transcript TEXT,
                    assistant_response TEXT NOT NULL,
                    retrieved_docs_json TEXT NOT NULL,
                    kb_hit INTEGER NOT NULL DEFAULT 0,
                    response_time_ms INTEGER NOT NULL,
                    intent TEXT,
                    fallback_reason TEXT,
                    trace_id TEXT NOT NULL,
                    recommended_action TEXT NOT NULL DEFAULT 'answer',
                    lead_capture_fields_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_traces (
                    trace_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    history_text TEXT NOT NULL,
                    kb_hit INTEGER NOT NULL DEFAULT 0,
                    top_k INTEGER NOT NULL,
                    threshold REAL NOT NULL,
                    filters_json TEXT NOT NULL,
                    retrieved_docs_json TEXT NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS satisfaction (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    created_at TEXT NOT NULL,
                    stars INTEGER NOT NULL,
                    feedback TEXT,
                    trigger TEXT NOT NULL DEFAULT 'manual',
                    feedback_category TEXT NOT NULL DEFAULT 'other'
                )
                """
            )

            self._add_column_if_missing(connection, "conversation_logs", "intent", "intent TEXT")
            self._add_column_if_missing(
                connection,
                "conversation_logs",
                "recommended_action",
                "recommended_action TEXT NOT NULL DEFAULT 'answer'",
            )
            self._add_column_if_missing(
                connection,
                "conversation_logs",
                "lead_capture_fields_json",
                "lead_capture_fields_json TEXT NOT NULL DEFAULT '[]'",
            )

            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_logs_conversation ON conversation_logs(conversation_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_logs_created_at ON conversation_logs(created_at)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_logs_intent ON conversation_logs(intent)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_logs_action ON conversation_logs(recommended_action)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_satisfaction_created_at ON satisfaction(created_at)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_satisfaction_conversation ON satisfaction(conversation_id)"
            )
            connection.commit()

    def save_retrieval_trace(
        self,
        conversation_id: str,
        query_text: str,
        history_text: str,
        kb_hit: bool,
        top_k: int,
        threshold: float,
        filters: dict,
        retrieved_documents: list[dict],
    ) -> str:
        trace_id = f"trace_{uuid4().hex[:12]}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO retrieval_traces (
                    trace_id, conversation_id, created_at, query_text, history_text,
                    kb_hit, top_k, threshold, filters_json, retrieved_docs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    conversation_id,
                    datetime.now().isoformat(),
                    query_text,
                    history_text,
                    1 if kb_hit else 0,
                    top_k,
                    threshold,
                    json.dumps(filters, ensure_ascii=False),
                    json.dumps(retrieved_documents, ensure_ascii=False),
                ),
            )
            connection.commit()
        return trace_id

    def log_conversation(
        self,
        conversation_id: str,
        input_mode: str,
        user_question: str,
        assistant_response: str,
        response_time_ms: int,
        kb_hit: bool,
        trace_id: str,
        retrieved_documents: list[dict],
        transcript: str | None = None,
        intent: str | None = None,
        fallback_reason: str | None = None,
        recommended_action: str = "answer",
        lead_capture_fields: list[str] | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversation_logs (
                    conversation_id, created_at, input_mode, user_question, transcript,
                    assistant_response, retrieved_docs_json, kb_hit, response_time_ms,
                    intent, fallback_reason, trace_id, recommended_action, lead_capture_fields_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    datetime.now().isoformat(),
                    input_mode,
                    user_question,
                    transcript,
                    assistant_response,
                    json.dumps(retrieved_documents, ensure_ascii=False),
                    1 if kb_hit else 0,
                    response_time_ms,
                    intent,
                    fallback_reason,
                    trace_id,
                    recommended_action,
                    json.dumps(lead_capture_fields or [], ensure_ascii=False),
                ),
            )
            connection.commit()

    def update_voice_transcript(self, conversation_id: str, trace_id: str, transcript: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE conversation_logs
                SET transcript = ?, input_mode = 'voice'
                WHERE conversation_id = ? AND trace_id = ?
                """,
                (transcript, conversation_id, trace_id),
            )
            connection.commit()

    def get_recent_history(self, conversation_id: str, limit: int = 5) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT user_question, assistant_response
                FROM conversation_logs
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()

        history: list[dict] = []
        for row in reversed(rows):
            history.append({"role": "user", "content": row["user_question"]})
            history.append({"role": "assistant", "content": row["assistant_response"]})
        return history

    def get_retrieval_trace(self, trace_id: str) -> RetrievalTraceResponse | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM retrieval_traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()

        if row is None:
            return None

        documents = [
            RetrievalDocument(**document)
            for document in json.loads(row["retrieved_docs_json"])
        ]
        return RetrievalTraceResponse(
            trace_id=row["trace_id"],
            conversation_id=row["conversation_id"],
            query_text=row["query_text"],
            history_text=row["history_text"],
            kb_hit=bool(row["kb_hit"]),
            top_k=row["top_k"],
            threshold=row["threshold"],
            filters=json.loads(row["filters_json"]),
            retrieved_documents=documents,
            created_at=row["created_at"],
        )

    @staticmethod
    def classify_feedback_category(feedback: str, explicit_category: str | None = None) -> str:
        if explicit_category in {"agent_ux", "course", "other"}:
            return explicit_category
        text = (feedback or "").strip()
        if not text:
            return "other"
        for category, keywords in FEEDBACK_CATEGORY_KEYWORDS.items():
            if any(keyword in text for keyword in keywords):
                return category
        return "other"

    def save_feedback(
        self,
        stars: int,
        feedback: str = "",
        conversation_id: str | None = None,
        trigger: str = "manual",
        feedback_category: str | None = None,
    ) -> int:
        resolved_category = self.classify_feedback_category(feedback, feedback_category)
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO satisfaction (
                    conversation_id, created_at, stars, feedback, trigger, feedback_category
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    datetime.now().isoformat(),
                    int(stars),
                    (feedback or "").strip(),
                    trigger or "manual",
                    resolved_category,
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)

    def _recent_conversations(self, limit: int = 20) -> list[RecentConversationItem]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT conversation_id, created_at, input_mode, intent, user_question, transcript,
                       assistant_response, kb_hit, response_time_ms, trace_id, fallback_reason
                FROM conversation_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            RecentConversationItem(
                conversation_id=row["conversation_id"],
                created_at=row["created_at"],
                input_mode=row["input_mode"],
                intent=row["intent"],
                user_question=row["user_question"],
                transcript=row["transcript"],
                assistant_response=row["assistant_response"],
                kb_hit=bool(row["kb_hit"]),
                response_time_ms=row["response_time_ms"],
                trace_id=row["trace_id"],
                fallback_reason=row["fallback_reason"],
            )
            for row in rows
        ]

    def get_statistics(self, limit: int = 20) -> dict:
        with self._connect() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM conversation_logs"
            ).fetchone()[0]
            avg_ms = connection.execute(
                "SELECT AVG(response_time_ms) FROM conversation_logs"
            ).fetchone()[0] or 0
            kb_hits = connection.execute(
                "SELECT COUNT(*) FROM conversation_logs WHERE kb_hit = 1"
            ).fetchone()[0]
            today = date.today().isoformat()
            today_count = connection.execute(
                "SELECT COUNT(*) FROM conversation_logs WHERE created_at LIKE ?",
                (f"{today}%",),
            ).fetchone()[0]
            satisfaction_count, satisfaction_avg = connection.execute(
                "SELECT COUNT(*), AVG(stars) FROM satisfaction"
            ).fetchone()
            lead_capture_count = connection.execute(
                "SELECT COUNT(*) FROM conversation_logs WHERE recommended_action = 'lead_capture'"
            ).fetchone()[0]
            voice_sessions = connection.execute(
                "SELECT COUNT(*) FROM conversation_logs WHERE input_mode = 'voice'"
            ).fetchone()[0]
            text_sessions = connection.execute(
                "SELECT COUNT(*) FROM conversation_logs WHERE input_mode = 'text'"
            ).fetchone()[0]

        kb_hit_rate = (kb_hits / total * 100) if total > 0 else 0.0
        recent_conversations = self._recent_conversations(limit=limit)
        return {
            "total_conversations": total,
            "avg_response_time_ms": int(avg_ms),
            "kb_hit_rate": round(kb_hit_rate, 2),
            "today_conversations": today_count,
            "satisfaction_count": int(satisfaction_count or 0),
            "satisfaction_avg": round(float(satisfaction_avg or 0.0), 2),
            "lead_capture_count": int(lead_capture_count or 0),
            "voice_sessions": int(voice_sessions or 0),
            "text_sessions": int(text_sessions or 0),
            "recent_conversations": recent_conversations,
        }

    def get_admin_overview(self, recent_limit: int = 12) -> dict:
        stats = self.get_statistics(limit=recent_limit)

        with self._connect() as connection:
            intent_rows = connection.execute(
                """
                SELECT COALESCE(intent, 'other') AS intent, COUNT(*) AS count
                FROM conversation_logs
                GROUP BY COALESCE(intent, 'other')
                ORDER BY count DESC, intent ASC
                """
            ).fetchall()

            feedback_rows = connection.execute(
                """
                SELECT id, conversation_id, created_at, stars, feedback, trigger, feedback_category
                FROM satisfaction
                ORDER BY id DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()

            lead_rows = connection.execute(
                """
                SELECT conversation_id, created_at, intent, user_question, assistant_response,
                       fallback_reason, lead_capture_fields_json
                FROM conversation_logs
                WHERE recommended_action = 'lead_capture'
                ORDER BY id DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()

            recent_rows = connection.execute(
                """
                SELECT conversation_id, created_at, input_mode, intent, user_question, transcript,
                       assistant_response, kb_hit, response_time_ms, trace_id, fallback_reason,
                       recommended_action
                FROM conversation_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()

        return {
            **stats,
            "intent_distribution": [
                AdminIntentBucket(intent=row["intent"], count=row["count"]) for row in intent_rows
            ],
            "recent_feedback": [
                AdminFeedbackItem(
                    id=row["id"],
                    conversation_id=row["conversation_id"],
                    created_at=row["created_at"],
                    stars=row["stars"],
                    feedback=row["feedback"] or "",
                    trigger=row["trigger"],
                    feedback_category=row["feedback_category"],
                )
                for row in feedback_rows
            ],
            "recent_lead_captures": [
                AdminLeadCaptureItem(
                    conversation_id=row["conversation_id"],
                    created_at=row["created_at"],
                    intent=row["intent"],
                    user_question=row["user_question"],
                    assistant_response=row["assistant_response"],
                    fallback_reason=row["fallback_reason"],
                    lead_capture_fields=json.loads(row["lead_capture_fields_json"] or "[]"),
                )
                for row in lead_rows
            ],
            "recent_conversations": [
                AdminConversationItem(
                    conversation_id=row["conversation_id"],
                    created_at=row["created_at"],
                    input_mode=row["input_mode"],
                    intent=row["intent"],
                    user_question=row["user_question"],
                    transcript=row["transcript"],
                    assistant_response=row["assistant_response"],
                    kb_hit=bool(row["kb_hit"]),
                    response_time_ms=row["response_time_ms"],
                    trace_id=row["trace_id"],
                    fallback_reason=row["fallback_reason"],
                    recommended_action=row["recommended_action"],
                )
                for row in recent_rows
            ],
        }
