"""Context-aware vocabulary and prompt builder for Faster-Whisper."""

from __future__ import annotations

from typing import Sequence

DEFAULT_VOCABULARY: tuple[str, ...] = (
    "ZETRO",
    "Gemini",
    "Ollama",
    "Faster-Whisper",
    "Python",
    "Antigravity",
    "VS Code",
    "PySide6",
    "SQLite",
)


class TranscriptionContextManager:
    """Builds concise, relevant context prompts and hotwords for Whisper."""

    def __init__(self, custom_vocabulary: Sequence[str] = ()) -> None:
        self._custom_vocabulary = self._dedupe_terms(custom_vocabulary)

    @staticmethod
    def _dedupe_terms(terms: Sequence[str]) -> tuple[str, ...]:
        seen: set[str] = set()
        result: list[str] = []
        for raw in terms:
            cleaned = raw.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                result.append(cleaned)
        return tuple(result)

    @property
    def vocabulary(self) -> tuple[str, ...]:
        """Return merged default and custom vocabulary terms."""
        return self._dedupe_terms((*DEFAULT_VOCABULARY, *self._custom_vocabulary))

    def set_custom_vocabulary(self, terms: Sequence[str]) -> None:
        """Update user-configured custom vocabulary terms."""
        self._custom_vocabulary = self._dedupe_terms(terms)

    def build_hotwords(self, max_terms: int = 16) -> str:
        """Return a concise comma-separated hotwords string for Whisper."""
        return ", ".join(self.vocabulary[:max_terms])

    def build_initial_prompt(
        self,
        recent_turns: Sequence[str] = (),
        max_chars: int = 220,
    ) -> str:
        """Build a focused initial prompt without overloading Whisper."""
        vocab_part = "Terms: " + ", ".join(self.vocabulary[:12]) + "."
        if not recent_turns:
            return vocab_part[:max_chars]

        # Include only the most recent short turn to avoid distorting new queries.
        latest = recent_turns[-1].strip().replace("\n", " ")
        if len(latest) > 80:
            latest = latest[:77] + "..."
        combined = f"{vocab_part} Context: {latest}"
        return combined[:max_chars]
