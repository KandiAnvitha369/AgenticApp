import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

# Ensure backend/.env is loaded before reading DATABASE_URL / CHECKPOINT_BACKEND
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=_env_path)
load_dotenv()

DEFAULT_DATABASE_URL = "postgresql://user:password@localhost:5432/personaldb"
DEFAULT_SESSION_TITLE = "New Study Session"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_dt(val: Any) -> str:
    if isinstance(val, datetime):
        return val.astimezone(timezone.utc).isoformat()
    return str(val) if val is not None else _now_iso()


class CheckpointStore:
    """
    Manages conversation session metadata and the LangGraph checkpoint saver.

    Defaults to PostgreSQL (`PostgresSaver` + `chat_sessions` table), and also
    supports `CHECKPOINT_BACKEND=memory` (`InMemorySaver`) for isolated unit tests.
    """

    def __init__(
        self,
        database_url: Optional[str] = None,
        backend: Optional[str] = None,
    ):
        self.backend = (backend or os.getenv("CHECKPOINT_BACKEND", "postgres")).strip().lower()
        self.database_url = (
            database_url
            or os.getenv("DATABASE_URL")
            or os.getenv("POSTGRES_URI")
            or DEFAULT_DATABASE_URL
        )
        self.pool = None
        self.checkpointer: BaseCheckpointSaver
        self._lock = threading.Lock()
        self._memory_sessions: Dict[str, Dict[str, Any]] = {}

        if self.backend == "memory":
            self.checkpointer = InMemorySaver()
            print("[INFO] CheckpointStore initialized with InMemorySaver.")
        elif self.backend == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg_pool import ConnectionPool

            self.pool = ConnectionPool(
                conninfo=self.database_url,
                min_size=1,
                max_size=10,
                kwargs={"autocommit": True, "prepare_threshold": 0},
                open=True,
            )
            self.checkpointer = PostgresSaver(self.pool)
            self.setup()
            print("[INFO] CheckpointStore initialized with PostgreSQL PostgresSaver.")
        else:
            raise ValueError(f"Unsupported CHECKPOINT_BACKEND '{self.backend}'. Use 'postgres' or 'memory'.")

    def setup(self) -> None:
        """Create LangGraph checkpoint tables and chat_sessions metadata table."""
        if self.backend != "postgres" or self.pool is None:
            return

        self.checkpointer.setup()
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_sessions (
                        session_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL DEFAULT 'New Study Session',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        message_count INTEGER NOT NULL DEFAULT 0,
                        last_checkpoint_id TEXT
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at
                    ON chat_sessions (updated_at DESC);
                    """
                )

    def is_healthy(self) -> bool:
        """Verify database / checkpoint backend connectivity."""
        if self.backend == "memory":
            return True
        if self.pool is None:
            return False
        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
            return True
        except Exception as e:
            print(f"[WARN] CheckpointStore health check failed: {e}")
            return False

    def create_session(
        self,
        title: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a new chat session record."""
        sid = (session_id or "").strip() or uuid.uuid4().hex
        clean_title = (title or "").strip() or DEFAULT_SESSION_TITLE

        if self.backend == "memory":
            with self._lock:
                now = _now_iso()
                record = {
                    "session_id": sid,
                    "title": clean_title,
                    "created_at": now,
                    "updated_at": now,
                    "message_count": 0,
                    "last_checkpoint_id": None,
                }
                self._memory_sessions[sid] = record
                return dict(record)

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_sessions (session_id, title)
                    VALUES (%s, %s)
                    ON CONFLICT (session_id) DO UPDATE
                    SET updated_at = NOW()
                    RETURNING session_id, title, created_at, updated_at, message_count, last_checkpoint_id;
                    """,
                    (sid, clean_title),
                )
                row = cur.fetchone()
        return self._row_to_dict(row)

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single session by ID, or None if not found."""
        if self.backend == "memory":
            with self._lock:
                rec = self._memory_sessions.get(session_id)
                return dict(rec) if rec else None

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, title, created_at, updated_at, message_count, last_checkpoint_id
                    FROM chat_sessions
                    WHERE session_id = %s;
                    """,
                    (session_id,),
                )
                row = cur.fetchone()
        return self._row_to_dict(row) if row else None

    def ensure_session(
        self,
        session_id: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return an existing session or create one if missing."""
        if session_id:
            existing = self.get_session(session_id)
            if existing is not None:
                return existing
        return self.create_session(title=title, session_id=session_id)

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List sessions ordered by most recently updated."""
        if self.backend == "memory":
            with self._lock:
                items = sorted(
                    self._memory_sessions.values(),
                    key=lambda s: s["updated_at"],
                    reverse=True,
                )
                return [dict(item) for item in items[:limit]]

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, title, created_at, updated_at, message_count, last_checkpoint_id
                    FROM chat_sessions
                    ORDER BY updated_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    def update_session(
        self,
        session_id: str,
        title: Optional[str] = None,
        message_count: Optional[int] = None,
        last_checkpoint_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update session title, message_count, and/or last_checkpoint_id."""
        if self.backend == "memory":
            with self._lock:
                rec = self._memory_sessions.get(session_id)
                if rec is None:
                    return None
                if title is not None and title.strip():
                    rec["title"] = title.strip()
                if message_count is not None:
                    rec["message_count"] = message_count
                if last_checkpoint_id is not None:
                    rec["last_checkpoint_id"] = last_checkpoint_id
                rec["updated_at"] = _now_iso()
                return dict(rec)

        sets = ["updated_at = NOW()"]
        params: List[Any] = []
        if title is not None and title.strip():
            sets.append("title = %s")
            params.append(title.strip())
        if message_count is not None:
            sets.append("message_count = %s")
            params.append(message_count)
        if last_checkpoint_id is not None:
            sets.append("last_checkpoint_id = %s")
            params.append(last_checkpoint_id)

        params.append(session_id)
        query = f"""
            UPDATE chat_sessions
            SET {', '.join(sets)}
            WHERE session_id = %s
            RETURNING session_id, title, created_at, updated_at, message_count, last_checkpoint_id;
        """
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                row = cur.fetchone()
        return self._row_to_dict(row) if row else None

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and purge all of its LangGraph checkpoints."""
        deleted = False
        if self.backend == "memory":
            with self._lock:
                deleted = self._memory_sessions.pop(session_id, None) is not None
        else:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM chat_sessions WHERE session_id = %s RETURNING session_id;",
                        (session_id,),
                    )
                    deleted = cur.fetchone() is not None

        if deleted:
            try:
                self.checkpointer.delete_thread(session_id)
            except Exception as e:
                print(f"[WARN] Failed to delete checkpoints for thread '{session_id}': {e}")
        return deleted

    def close(self) -> None:
        """Close underlying database connection pool if open."""
        if self.pool is not None:
            try:
                self.pool.close()
            except Exception as e:
                print(f"[WARN] Error closing CheckpointStore pool: {e}")
            finally:
                self.pool = None

    @staticmethod
    def _row_to_dict(row: tuple) -> Dict[str, Any]:
        return {
            "session_id": row[0],
            "title": row[1],
            "created_at": _format_dt(row[2]),
            "updated_at": _format_dt(row[3]),
            "message_count": int(row[4] or 0),
            "last_checkpoint_id": row[5],
        }
