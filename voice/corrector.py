"""Lightweight, meaning-preserving English transcription corrector."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence


@dataclass(frozen=True)
class CorrectionResult:
    """Result of local transcription post-processing."""

    raw_text: str
    corrected_text: str
    changed: bool
    applied_rules: tuple[str, ...] = ()


# Conservative phonetic / spacing fixes for ZETRO technical vocabulary.
_TECH_REPLACEMENTS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\b(?:zet[tr]o|setro|zetrow|zitro)\b", re.IGNORECASE), "ZETRO", "term:ZETRO"),
    (re.compile(r"\b(?:gem\s+in\s+i|jemini|gemeni|geminii)\b", re.IGNORECASE), "Gemini", "term:Gemini"),
    (re.compile(r"\b(?:o\s+lama|oh\s+lama|ollama)\b", re.IGNORECASE), "Ollama", "term:Ollama"),
    (re.compile(r"\b(?:faster\s+whisper|fast\s+whisper)\b", re.IGNORECASE), "Faster-Whisper", "term:Faster-Whisper"),
    (re.compile(r"\b(?:anti\s+gravity|antigravity)\b", re.IGNORECASE), "Antigravity", "term:Antigravity"),
    (re.compile(r"\b(?:v\s*s\s+code|vs\s+code|visual\s+studio\s+code)\b", re.IGNORECASE), "VS Code", "term:VS Code"),
    (re.compile(r"\b(?:pie\s*side\s*6|pyside\s*6)\b", re.IGNORECASE), "PySide6", "term:PySide6"),
    (re.compile(r"\b(?:sequel\s*lite|sql\s*lite|sqlite)\b", re.IGNORECASE), "SQLite", "term:SQLite"),
    (re.compile(r"\bpython\b", re.IGNORECASE), "Python", "term:Python"),
)


class TranscriptionCorrector:
    """Applies conservative local vocabulary & formatting corrections.

    Never calls cloud LLMs, never invents instructions, and preserves the raw
    transcript for inspection.
    """

    def __init__(self, custom_vocabulary: Sequence[str] = ()) -> None:
        self._custom_patterns: list[tuple[re.Pattern[str], str]] = []
        for term in custom_vocabulary:
            cleaned = term.strip()
            if cleaned:
                self._custom_patterns.append(
                    (re.compile(rf"\b{re.escape(cleaned)}\b", re.IGNORECASE), cleaned)
                )

    def correct(self, raw_text: str, confidence: float = 0.0) -> CorrectionResult:
        """Apply safe local corrections while preserving speaker meaning."""
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if not cleaned:
            return CorrectionResult(raw_text=raw_text, corrected_text="", changed=False)

        # If confidence is very low, preserve raw transcript without altering words.
        if confidence < -1.2:
            return CorrectionResult(
                raw_text=raw_text,
                corrected_text=cleaned,
                changed=False,
                applied_rules=("low_confidence_preserved",),
            )

        updated = cleaned
        applied: list[str] = []

        for pattern, replacement, rule_name in _TECH_REPLACEMENTS:
            new_text = pattern.sub(replacement, updated)
            if new_text != updated:
                updated = new_text
                applied.append(rule_name)

        for pattern, exact_term in self._custom_patterns:
            new_text = pattern.sub(exact_term, updated)
            if new_text != updated:
                updated = new_text
                applied.append(f"vocab:{exact_term}")

        # Capitalize leading character gently if lowercase
        if updated and updated[0].islower():
            updated = updated[0].upper() + updated[1:]

        return CorrectionResult(
            raw_text=raw_text,
            corrected_text=updated,
            changed=(updated != cleaned),
            applied_rules=tuple(applied),
        )
