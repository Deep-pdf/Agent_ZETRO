"""Tests for ZETRO's upgraded voice recognition, preprocessing, context, and correction pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Sequence
from unittest.mock import MagicMock, patch

import numpy as np
from PySide6.QtWidgets import QApplication

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from providers.base_provider import BaseProvider, ChatMessage, ProviderResponse
from voice.audio import AudioPreprocessor
from voice.config import VoiceSettings
from voice.context import TranscriptionContextManager
from voice.corrector import TranscriptionCorrector
from voice.stt import LocalSTT, TranscriptionResult, detect_compute_backend


class _StubProvider(BaseProvider):
    def __init__(self, name: str, model: str) -> None:
        self._name = name
        self._model = model

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        return ProviderResponse(content="ok", model=self._model, provider=self._name)


def test_audio_preprocessor_resamples_normalizes_and_detects_clipping() -> None:
    """Verify mono conversion, 48k->16k resampling, normalization, and clipping flag."""
    # Quiet stereo 48kHz tone (0.5s -> 24000 samples per channel -> 8000 samples at 16kHz)
    t = np.linspace(0.0, 0.5, 24000, endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t) * 0.05, np.sin(2 * np.pi * 440 * t) * 0.05], axis=1)
    prep = AudioPreprocessor.process(stereo, orig_samplerate=48000, noise_suppression=True)

    assert prep.audio.ndim == 1
    assert prep.audio.shape == (8000,)
    assert prep.clipped is False
    assert prep.peak > 0.5  # Normalized up from 0.05

    # Clipped signal detection
    clipped_audio = np.ones(8000, dtype=np.float32)
    prep_clip = AudioPreprocessor.process(clipped_audio, orig_samplerate=16000, noise_suppression=False)
    assert prep_clip.clipped is True
    assert prep_clip.clipping_ratio == 1.0


def test_context_manager_builds_bounded_prompt_and_hotwords() -> None:
    """Verify TranscriptionContextManager stays concise and includes custom terms."""
    ctx = TranscriptionContextManager(custom_vocabulary=("FastAPI", "CUDA", "fastapi"))
    assert "ZETRO" in ctx.vocabulary
    assert "FastAPI" in ctx.vocabulary
    assert len([t for t in ctx.vocabulary if t.lower() == "fastapi"]) == 1

    prompt = ctx.build_initial_prompt(recent_turns=("What is the weather in Tokyo?",), max_chars=220)
    assert len(prompt) <= 220
    assert "ZETRO" in prompt
    assert "Gemini" in prompt
    assert "weather in Tokyo" in prompt


def test_corrector_fixes_technical_terms_and_preserves_meaning() -> None:
    """Verify TranscriptionCorrector fixes known terms without altering numbers or low-conf text."""
    corr = TranscriptionCorrector(custom_vocabulary=("FastAPI",))

    res = corr.correct("hey setro check gemeni and o lama with vs code on 2026-12-04", confidence=-0.2)
    assert res.changed is True
    assert "ZETRO" in res.corrected_text
    assert "Gemini" in res.corrected_text
    assert "Ollama" in res.corrected_text
    assert "VS Code" in res.corrected_text
    assert "2026-12-04" in res.corrected_text

    # Very low confidence preserves raw text without rewriting
    low = corr.correct("setro maybe gemeni 42", confidence=-1.5)
    assert low.changed is False
    assert low.corrected_text == "setro maybe gemeni 42"


def test_detect_compute_backend_falls_back_when_cublas_missing() -> None:
    """Verify GPU presence alone does not select CUDA when cublas64_12.dll is absent."""
    with (
        patch("voice.stt.ctranslate2.get_cuda_device_count", return_value=1),
        patch("voice.stt.sys.platform", "win32"),
        patch("voice.stt.ctypes.WinDLL", side_effect=OSError("missing cublas64_12.dll")),
    ):
        backend = detect_compute_backend()
    assert backend.device == "cpu"
    assert backend.compute_type == "int8"


def test_shared_pipeline_confidence_and_uncertainty_confirmation(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify uncertain transcriptions are flagged for review and not auto-submitted."""
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (
        [SimpleNamespace(text="open vs code maybe", avg_logprob=-1.05)],
        SimpleNamespace(language="en"),
    )
    stt = LocalSTT(model_size="base.en", model_instance=mock_model)
    audio = (np.sin(2 * np.pi * 300 * np.arange(8000) / 16000) * 0.2).astype(np.float32)

    res = stt.transcribe_with_pipeline(
        audio,
        performance_mode="balanced",
        confidence_threshold=-0.75,
    )
    assert res.is_uncertain is True
    assert "VS Code" in res.text
    assert mock_model.transcribe.call_args.kwargs["beam_size"] == 3

    settings = Settings(provider="gemini", db_path=tmp_path / "uncertain.sqlite3")
    brain = ZetroBrain(AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m")}))
    window = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        voice_settings=VoiceSettings(confidence_threshold=-0.75),
        stt=stt,
        tts=MagicMock(),
        recorder=MagicMock(),
        auto_discover=False,
    )

    with patch.object(window, "_on_send_message") as mock_send:
        window._on_transcription_finished(res)
        mock_send.assert_not_called()  # Never silently submits uncertain transcript
        assert "VS Code" in window.terminal_screen.input_field.text()
        assert "UNCERTAIN" in window.terminal_screen.voice_status_label.text()

    window.close()
