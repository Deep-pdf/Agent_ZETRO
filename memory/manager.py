"""High-level memory management and safety filtering for ZETRO."""

from __future__ import annotations

from pathlib import Path
import re

from memory.sqlite_store import (
    ConversationRecord,
    MemoryRecord,
    SQLiteMemoryStore,
)

# Patterns that look like API keys, tokens, or passwords and must never be stored.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(
        r"\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|private[_-]?key)\b\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and",
        "in", "on", "at", "for", "with", "it", "my", "me", "i", "you", "your",
        "what", "who", "when", "where", "why", "how", "do", "does", "did",
    }
)


def looks_like_secret(text: str) -> bool:
    """Return True if the text appears to contain a secret, password, or API key."""
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _extract_keywords(text: str) -> set[str]:
    """Extract normalized non-stopword tokens for lightweight relevance matching."""
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return {tok for tok in tokens if len(tok) >= 2 and tok not in _STOPWORDS}


class MemoryManager:
    """Coordinates safe storage and retrieval of ZETRO memories and history."""

    def __init__(self, db_path: Path) -> None:
        self._store = SQLiteMemoryStore(db_path=db_path)

    @property
    def db_path(self) -> Path:
        """Return the underlying SQLite database path."""
        return self._store.db_path

    def save_memory(self, content: str, category: str = "general") -> tuple[MemoryRecord, bool]:
        """Validate and save a user fact or preference.

        Raises:
            ValueError: If the content is empty or appears to contain a secret.
        """
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        if looks_like_secret(cleaned):
            raise ValueError(
                "Refused to save memory: text appears to contain an API key, password, or secret."
            )
        return self._store.upsert_memory(content=cleaned, category=category)

    def update_memory(self, memory_id: int, new_content: str) -> MemoryRecord | None:
        """Update an existing memory after validating it is non-empty and safe."""
        cleaned = new_content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        if looks_like_secret(cleaned):
            raise ValueError(
                "Refused to save memory: text appears to contain an API key, password, or secret."
            )
        return self._store.update_memory(memory_id=memory_id, new_content=cleaned)

    def get_memory(self, memory_id: int) -> MemoryRecord | None:
        """Fetch a single memory by ID."""
        return self._store.get_memory(memory_id)

    def list_memories(self, limit: int = 50) -> list[MemoryRecord]:
        """List saved memories ordered by most recently updated."""
        return self._store.list_memories(limit=limit)

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a saved memory by ID."""
        return self._store.delete_memory(memory_id)

    def retrieve_relevant_memories(self, query: str, limit: int = 5) -> list[MemoryRecord]:
        """Retrieve relevant saved memories for a user query.

        Scores memories by keyword overlap and fills remaining slots with the
        most recently updated memories so general preferences remain available.
        """
        if limit <= 0:
            return []

        all_memories = self._store.list_memories(limit=200)
        if not all_memories:
            return []

        query_keywords = _extract_keywords(query)
        if not query_keywords:
            return all_memories[:limit]

        scored: list[tuple[int, int, MemoryRecord]] = []
        for idx, mem in enumerate(all_memories):
            mem_keywords = _extract_keywords(mem.content)
            overlap = len(query_keywords & mem_keywords)
            # Secondary key `-idx` preserves recency order from `list_memories`.
            scored.append((overlap, -idx, mem))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def log_turn(
        self,
        role: str,
        content: str,
        provider: str | None = None,
        model: str | None = None,
    ) -> ConversationRecord:
        """Persist a conversation turn if it does not contain raw secrets."""
        safe_content = "[REDACTED SECRET]" if looks_like_secret(content) else content
        return self._store.append_conversation(
            role=role,
            content=safe_content,
            provider=provider,
            model=model,
        )

    def get_recent_history(self, limit: int = 20) -> list[ConversationRecord]:
        """Return recent persisted conversation turns in chronological order."""
        return self._store.get_recent_conversation(limit=limit)

    def clear_history(self) -> int:
        """Clear persisted conversation history while preserving user memories."""
        return self._store.clear_conversation_history()
