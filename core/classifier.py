"""Lightweight, zero-API-call task classifier for ZETRO AUTO routing."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class RoutingRules:
    """Configurable heuristics for local vs. cloud provider selection."""

    simple_provider: str = "ollama"
    complex_provider: str = "gemini"
    offline_provider: str = "ollama"
    complex_char_threshold: int = 220
    complex_word_threshold: int = 40
    coding_keywords: tuple[str, ...] = (
        "python",
        "code",
        "coding",
        "debug",
        "traceback",
        "exception",
        "refactor",
        "function",
        "class",
        "algorithm",
        "sql",
        "regex",
        "api",
        "docker",
        "git",
        "javascript",
        "typescript",
        "pyside6",
        "pytest",
        "bug",
        "compile",
        "syntax",
        "script",
    )
    reasoning_keywords: tuple[str, ...] = (
        "analyze",
        "analyse",
        "architecture",
        "compare",
        "contrast",
        "design",
        "explain why",
        "step by step",
        "tradeoff",
        "trade-off",
        "optimize",
        "strategy",
        "evaluate",
        "summarize",
        "plan",
        "review",
    )
    simple_phrases: frozenset[str] = frozenset(
        {
            "hi",
            "hello",
            "hey",
            "yo",
            "thanks",
            "thank you",
            "ok",
            "okay",
            "bye",
            "goodbye",
            "good morning",
            "good afternoon",
            "good evening",
            "good night",
            "how are you",
            "what is your name",
            "who are you",
        }
    )


@dataclass(frozen=True)
class ClassificationResult:
    """Outcome of classifying a user prompt locally."""

    task_type: str  # "simple" or "complex"
    target_provider: str  # "ollama" or "gemini"
    reason: str


class TaskClassifier:
    """Fast, deterministic local classifier that avoids extra AI API calls."""

    def __init__(self, rules: RoutingRules | None = None) -> None:
        self._rules = rules if rules is not None else RoutingRules()

    @property
    def rules(self) -> RoutingRules:
        """Return active RoutingRules."""
        return self._rules

    def classify(self, prompt: str, is_online: bool = True) -> ClassificationResult:
        """Classify a prompt and choose a preferred provider."""
        cleaned = prompt.strip()
        lowered = cleaned.lower()

        if not is_online:
            return ClassificationResult(
                task_type="simple",
                target_provider=self._rules.offline_provider,
                reason="Offline mode detected -> Ollama",
            )

        normalized_greeting = re.sub(r"[!?.]+$", "", lowered).strip()
        if normalized_greeting in self._rules.simple_phrases:
            return ClassificationResult(
                task_type="simple",
                target_provider=self._rules.simple_provider,
                reason="Simple greeting/conversation -> Ollama",
            )

        # Code fences or multi-line blocks strongly indicate coding/complex tasks
        if "```" in cleaned or "\n" in cleaned and len(cleaned) > 80:
            return ClassificationResult(
                task_type="complex",
                target_provider=self._rules.complex_provider,
                reason="Multi-line or code-block query -> Gemini",
            )

        # Coding keyword check (word-boundary aware)
        for kw in self._rules.coding_keywords:
            if re.search(rf"\b{re.escape(kw)}\b", lowered):
                return ClassificationResult(
                    task_type="complex",
                    target_provider=self._rules.complex_provider,
                    reason=f"Coding/technical task ('{kw}') -> Gemini",
                )

        # Reasoning keyword check
        for kw in self._rules.reasoning_keywords:
            if kw in lowered:
                return ClassificationResult(
                    task_type="complex",
                    target_provider=self._rules.complex_provider,
                    reason=f"Complex reasoning task ('{kw}') -> Gemini",
                )

        # Length-based complexity check
        word_count = len(cleaned.split())
        if (
            len(cleaned) >= self._rules.complex_char_threshold
            or word_count >= self._rules.complex_word_threshold
        ):
            return ClassificationResult(
                task_type="complex",
                target_provider=self._rules.complex_provider,
                reason="Detailed/long query -> Gemini",
            )

        return ClassificationResult(
            task_type="simple",
            target_provider=self._rules.simple_provider,
            reason="Simple everyday conversation -> Ollama",
        )
