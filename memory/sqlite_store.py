"""SQLite persistence layer for ZETRO conversation history and user memories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase text for duplicate detection."""
    return re.sub(r"\s+", " ", text.strip()).lower()


@dataclass(frozen=True)
class MemoryRecord:
    """Represents a saved user fact or preference in SQLite."""

    id: int
    content: str
    category: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ConversationRecord:
    """Represents a persisted conversation turn in SQLite."""

    id: int
    role: str
    content: str
    provider: str | None
    model: str | None
    created_at: str


class SQLiteMemoryStore:
    """Manages local SQLite tables for conversation history and user memories."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @property
    def db_path(self) -> Path:
        """Return the path to the SQLite database file."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with row factory enabled."""
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initialize required tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    normalized_content TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL DEFAULT 'general',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    provider TEXT,
                    model TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_memory(self, content: str, category: str = "general") -> tuple[MemoryRecord, bool]:
        """Insert a new memory or refresh `updated_at` if a duplicate exists.

        Returns:
            Tuple of `(MemoryRecord, created)` where `created` is True for a new
            row and False if an identical normalized memory already existed.
        """
        cleaned = content.strip()
        normalized = _normalize_text(cleaned)
        now = _utc_now_iso()

        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id, content, category, created_at, updated_at
                FROM user_memories
                WHERE normalized_content = ?
                """,
                (normalized,),
            ).fetchone()

            if existing is not None:
                conn.execute(
                    """
                    UPDATE user_memories
                    SET updated_at = ?, category = ?
                    WHERE id = ?
                    """,
                    (now, category.strip() or existing["category"], existing["id"]),
                )
                conn.commit()
                updated = conn.execute(
                    """
                    SELECT id, content, category, created_at, updated_at
                    FROM user_memories
                    WHERE id = ?
                    """,
                    (existing["id"],),
                ).fetchone()
                return (
                    MemoryRecord(
                        id=updated["id"],
                        content=updated["content"],
                        category=updated["category"],
                        created_at=updated["created_at"],
                        updated_at=updated["updated_at"],
                    ),
                    False,
                )

            cursor = conn.execute(
                """
                INSERT INTO user_memories (content, normalized_content, category, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cleaned, normalized, category.strip() or "general", now, now),
            )
            conn.commit()
            row_id = int(cursor.lastrowid)
            return (
                MemoryRecord(
                    id=row_id,
                    content=cleaned,
                    category=category.strip() or "general",
                    created_at=now,
                    updated_at=now,
                ),
                True,
            )

    def update_memory(self, memory_id: int, new_content: str) -> MemoryRecord | None:
        """Update the content and `updated_at` timestamp of an existing memory."""
        cleaned = new_content.strip()
        normalized = _normalize_text(cleaned)
        now = _utc_now_iso()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE user_memories
                SET content = ?, normalized_content = ?, updated_at = ?
                WHERE id = ?
                """,
                (cleaned, normalized, now, memory_id),
            )
            conn.commit()
            if cursor.rowcount == 0:
                return None

            row = conn.execute(
                """
                SELECT id, content, category, created_at, updated_at
                FROM user_memories
                WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
            return MemoryRecord(
                id=row["id"],
                content=row["content"],
                category=row["category"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

    def get_memory(self, memory_id: int) -> MemoryRecord | None:
        """Fetch a single memory by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, content, category, created_at, updated_at
                FROM user_memories
                WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
            if row is None:
                return None
            return MemoryRecord(
                id=row["id"],
                content=row["content"],
                category=row["category"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

    def list_memories(self, limit: int = 50) -> list[MemoryRecord]:
        """Return saved memories ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, content, category, created_at, updated_at
                FROM user_memories
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
            return [
                MemoryRecord(
                    id=row["id"],
                    content=row["content"],
                    category=row["category"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
                for row in rows
            ]

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory by ID. Returns True if a row was deleted."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM user_memories WHERE id = ?",
                (memory_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def append_conversation(
        self,
        role: str,
        content: str,
        provider: str | None = None,
        model: str | None = None,
    ) -> ConversationRecord:
        """Persist a conversation message with timestamp."""
        now = _utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO conversation_history (role, content, provider, model, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (role, content, provider, model, now),
            )
            conn.commit()
            return ConversationRecord(
                id=int(cursor.lastrowid),
                role=role,
                content=content,
                provider=provider,
                model=model,
                created_at=now,
            )

    def get_recent_conversation(self, limit: int = 20) -> list[ConversationRecord]:
        """Return recent conversation turns in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, provider, model, created_at
                FROM conversation_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
            records = [
                ConversationRecord(
                    id=row["id"],
                    role=row["role"],
                    content=row["content"],
                    provider=row["provider"],
                    model=row["model"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]
            records.reverse()
            return records

    def clear_conversation_history(self) -> int:
        """Delete all rows from `conversation_history` (keeps `user_memories`)."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM conversation_history")
            conn.commit()
            return int(cursor.rowcount)
