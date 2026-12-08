"""Background workers for AI requests, discovery, STT, and TTS in ZETRO GUI."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import (
    ConnectionStatus,
    DiscoverySnapshot,
    ProviderStatus,
    discover_ollama,
    run_full_discovery,
    verify_gemini,
    verify_groq,
    verify_openai,
)
from providers.base_provider import ProviderError
from security.permissions import PermissionManager
from tasks.models import TaskStatus
from tools.search_service import parse_search_query, search_filesystem_smart
from voice.config import VoiceSettings
from voice.stt import LocalSTT, STTError, TranscriptionResult
from voice.tts import LocalTTS, TTSError

if TYPE_CHECKING:
    from tasks.executor import TaskExecutor
    from tasks.manager import TaskManager


class ChatWorker(QObject):
    """Executes `ZetroBrain.ask()` or `TaskExecutor.execute()` on a worker thread."""

    finished = Signal(object)
    error = Signal(str)
    cancelled = Signal(str)
    paused = Signal(str)
    task_updated = Signal(str)
    approval_requested = Signal(str)
    disambiguation_requested = Signal(str, str, list)

    def __init__(
        self,
        brain: ZetroBrain,
        message: str,
        task_manager: TaskManager | None = None,
        task_id: str | None = None,
        cancel_event: threading.Event | None = None,
        task_executor: TaskExecutor | None = None,
        pause_event: threading.Event | None = None,
        resume_from_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self._brain = brain
        self._message = message
        self._task_manager = task_manager
        self._task_id = task_id
        self._cancel_event = cancel_event or threading.Event()
        self._pause_event = pause_event or threading.Event()
        self._resume_from_checkpoint = resume_from_checkpoint
        self._task_executor = task_executor

    def _is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @Slot()
    def run(self) -> None:
        """Run the AI request or real TaskExecutor pipeline."""
        tm = self._task_manager
        tid = self._task_id

        if self._task_executor is not None and tid is not None:
            outcome = self._task_executor.execute(
                task_id=tid,
                request_text=self._message,
                cancel_event=self._cancel_event,
                pause_event=self._pause_event,
                resume_from_checkpoint=self._resume_from_checkpoint,
                on_update=self.task_updated.emit,
                on_approval_requested=self.approval_requested.emit,
                on_disambiguation_requested=lambda t, p, c: self.disambiguation_requested.emit(
                    t, p, list(c)
                ),
            )
            if outcome.status == TaskStatus.CANCELLED:
                self.cancelled.emit(tid)
            elif outcome.status == TaskStatus.PAUSED:
                self.paused.emit(tid)
            elif outcome.status == TaskStatus.FAILED:
                self.error.emit(outcome.error or "Task execution failed.")
            elif outcome.response is not None:
                self.finished.emit(outcome.response)
            return

        actions: list[str] = []

        if tm is not None and tid is not None:
            if self._is_cancelled():
                tm.cancel_task(tid, actions_performed=actions)
                self.task_updated.emit(tid)
                self.cancelled.emit(tid)
                return

            tm.transition(
                tid,
                TaskStatus.PLANNING,
                activity="Analyzing request & routing provider",
                progress_percent=None,
                event_message="Planning execution and selecting AI provider",
            )
            self.task_updated.emit(tid)
            actions.append("Analyzed request and selected AI provider")

            if self._is_cancelled():
                tm.cancel_task(tid, actions_performed=actions)
                self.task_updated.emit(tid)
                self.cancelled.emit(tid)
                return

            tm.transition(
                tid,
                TaskStatus.RUNNING,
                activity=f"Executing via {self._brain.active_provider_name.upper()}",
                progress_percent=None,
                event_message="Executing query through ZetroBrain",
            )
            self.task_updated.emit(tid)

        try:
            response = self._brain.ask(self._message)
            actions.append(f"Generated response via {response.provider} ({response.model})")
            if self._brain.memory_manager is not None:
                actions.append("Persisted conversation turn to local SQLite memory")

            if tm is not None and tid is not None:
                if self._is_cancelled():
                    tm.cancel_task(tid, actions_performed=actions)
                    self.task_updated.emit(tid)
                    self.cancelled.emit(tid)
                    return
                tm.complete_task(
                    tid,
                    result_text=response.content,
                    provider=response.provider,
                    model=response.model,
                    actions_performed=actions,
                )
                self.task_updated.emit(tid)

            self.finished.emit(response)
        except ProviderError as exc:
            if tm is not None and tid is not None:
                tm.fail_task(
                    tid,
                    error_text=str(exc),
                    provider=self._brain.active_provider_name,
                    model=self._brain.active_model_name,
                    actions_performed=actions,
                )
                self.task_updated.emit(tid)
            self.error.emit(str(exc))
        except Exception as exc:
            err_msg = f"Unexpected error: {type(exc).__name__}"
            if tm is not None and tid is not None:
                tm.fail_task(
                    tid,
                    error_text=err_msg,
                    provider=self._brain.active_provider_name,
                    model=self._brain.active_model_name,
                    actions_performed=actions,
                )
                self.task_updated.emit(tid)
            self.error.emit(err_msg)


class DiscoveryWorker(QObject):
    """Runs provider connectivity checks and Ollama model discovery off the GUI thread."""

    finished = Signal(object)

    def __init__(
        self,
        settings: Settings,
        mode: str = "all",
        previous_snapshot: DiscoverySnapshot | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._mode = mode
        self._previous = previous_snapshot

    @Slot()
    def run(self) -> None:
        """Execute discovery/verification and emit a DiscoverySnapshot."""
        if self._mode == "all" or self._previous is None:
            snapshot = run_full_discovery(self._settings)
            self.finished.emit(snapshot)
            return

        gemini = self._previous.gemini
        openai = self._previous.openai
        groq = self._previous.groq
        ollama = self._previous.ollama
        ollama_models = self._previous.ollama_models

        if self._mode == "ollama":
            ollama, ollama_models = discover_ollama(
                self._settings.ollama_base_url,
                self._settings.ollama_model,
            )
        elif self._mode == "gemini":
            gemini = verify_gemini(
                self._settings.gemini_api_key,
                self._settings.gemini_model,
            )
        elif self._mode == "openai":
            openai = verify_openai(
                self._settings.openai_api_key,
                self._settings.openai_model,
            )
        elif self._mode == "groq":
            groq = verify_groq(
                self._settings.groq_api_key,
                self._settings.groq_model,
            )

        self.finished.emit(
            DiscoverySnapshot(
                gemini=gemini,
                openai=openai,
                groq=groq,
                ollama=ollama,
                ollama_models=ollama_models,
            )
        )


class ProviderConnectionWorker(QObject):
    """Runs an async minimal API connection check for a single cloud provider card."""

    result_ready = Signal(str, object)

    def __init__(self, provider_id: str, api_key: str | None, model: str) -> None:
        super().__init__()
        self._provider_id = provider_id.strip().lower()
        self._api_key = api_key
        self._model = model.strip()

    @Slot()
    def run(self) -> None:
        if self._provider_id == "gemini":
            status = verify_gemini(self._api_key, self._model)
        elif self._provider_id == "openai":
            status = verify_openai(self._api_key, self._model)
        elif self._provider_id == "groq":
            status = verify_groq(self._api_key, self._model)
        else:
            status = ProviderStatus(
                provider=self._provider_id,
                status=ConnectionStatus.NOT_CONFIGURED,
                model=self._model,
                detail="Provider adapter is future-ready (not yet implemented).",
            )
        self.result_ready.emit(self._provider_id, status)


class TranscriptionWorker(QObject):
    """Runs the shared local STT + context + correction pipeline on a worker thread."""

    finished = Signal(object)  # Emits TranscriptionResult
    error = Signal(str)

    def __init__(
        self,
        stt: LocalSTT,
        audio: np.ndarray,
        voice_settings: VoiceSettings | None = None,
        recent_turns: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self._stt = stt
        self._audio = audio
        self._voice = voice_settings if voice_settings is not None else VoiceSettings()
        self._recent_turns = recent_turns

    @Slot()
    def run(self) -> None:
        """Execute shared STT pipeline and emit TranscriptionResult or error."""
        try:
            result: TranscriptionResult = self._stt.transcribe_with_pipeline(
                self._audio,
                language=self._voice.stt_language,
                performance_mode=self._voice.performance_mode,
                noise_suppression=self._voice.noise_suppression_enabled,
                context_correction=self._voice.context_correction_enabled,
                confidence_threshold=self._voice.confidence_threshold,
                custom_vocabulary=self._voice.custom_vocabulary,
                recent_turns=self._recent_turns,
                use_vad=True,
            )
            self.finished.emit(result)
        except STTError as exc:
            self.error.emit(str(exc))
        except Exception as exc:
            self.error.emit(f"Transcription error: {type(exc).__name__}")


class TTSWorker(QObject):
    """Runs local TTS playback on a worker thread."""

    finished = Signal(bool)
    error = Signal(str)

    def __init__(
        self,
        tts: LocalTTS,
        text: str,
        voice_name: str,
        speed: float,
        volume: float,
    ) -> None:
        super().__init__()
        self._tts = tts
        self._text = text
        self._voice_name = voice_name
        self._speed = speed
        self._volume = volume

    @Slot()
    def run(self) -> None:
        """Speak text locally and emit completion status."""
        try:
            spoken = self._tts.speak(
                self._text,
                voice_name=self._voice_name,
                speed=self._speed,
                volume=self._volume,
            )
            self.finished.emit(spoken)
        except TTSError as exc:
            self.error.emit(str(exc))
        except Exception as exc:
            self.error.emit(f"Speech output error: {type(exc).__name__}")


class FileSearchWorker(QObject):
    """Runs ZETRO's smart filesystem search engine asynchronously on a worker thread."""

    progress = Signal(int, int, str)  # dirs_scanned, files_scanned, current_root
    finished = Signal(object)  # SearchResultSummary
    error = Signal(str)

    def __init__(
        self,
        permission_manager: PermissionManager,
        query_text: str,
        directory: str = "",
        use_cache: bool = True,
    ) -> None:
        super().__init__()
        self._permissions = permission_manager
        self._query_text = query_text
        self._directory = directory
        self._use_cache = use_cache
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation of the active search."""
        self._cancel_event.set()

    @Slot()
    def run(self) -> None:
        """Execute smart filesystem search and emit progress/results."""
        try:
            parsed = parse_search_query(self._query_text)
            summary = search_filesystem_smart(
                permission_manager=self._permissions,
                query=parsed,
                directory=self._directory.strip() or None,
                cancel_event=self._cancel_event,
                on_progress=lambda d, f, r: self.progress.emit(d, f, r),
                use_cache=self._use_cache,
            )
            self.finished.emit(summary)
        except Exception as exc:
            self.error.emit(f"Search failed ({type(exc).__name__}): {exc}")
