"""Mocked tests for ZETRO's local Voice Assistant system (STT, TTS, GUI)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Sequence
from unittest.mock import MagicMock, patch

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from config.preferences import load_voice_preferences, save_voice_preferences
from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from memory.manager import MemoryManager
from providers.base_provider import BaseProvider, ChatMessage, ProviderResponse
from voice.audio import AudioError, AudioRecorder, list_microphones
from voice.config import VoiceSettings
from voice.stt import LocalSTT
from voice.tts import LocalTTS, sanitize_for_speech


class _StubProvider(BaseProvider):
    def __init__(self, name: str, model: str, reply: str = "Voice reply") -> None:
        self._name = name
        self._model = model
        self._reply = reply

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        return ProviderResponse(content=self._reply, model=self._model, provider=self._name)


def test_microphone_detection_and_unavailable_handling() -> None:
    """Verify microphone enumeration and graceful handling when none exist."""
    fake_devices = [
        {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000},
        {"name": "USB Mic", "max_input_channels": 1, "default_samplerate": 16000},
    ]
    with patch("voice.audio.sd.query_devices", return_value=fake_devices):
        mics = list_microphones()
    assert len(mics) == 1
    assert mics[0].name == "USB Mic"

    recorder = AudioRecorder()
    with patch("voice.audio.sd.query_devices", return_value=[]):
        with pytest.raises(AudioError, match="No microphone detected"):
            recorder.start()


def test_audio_recorder_start_stop_in_memory_only() -> None:
    """Verify AudioRecorder captures chunks in memory and releases stream on stop."""
    fake_stream = MagicMock()
    with (
        patch("voice.audio.list_microphones", return_value=[MagicMock(name="Mic", index=0)]),
        patch("voice.audio.sd.InputStream", return_value=fake_stream),
    ):
        recorder = AudioRecorder()
        recorder.start()
        recorder._calibrated = True
        assert recorder.is_recording is True
        recorder._audio_callback(np.ones((160, 1), dtype=np.float32) * 0.2, 160, None, None)
        recorder._audio_callback(np.ones((160, 1), dtype=np.float32) * 0.2, 160, None, None)
        audio = recorder.stop()

    assert recorder.is_recording is False
    assert audio.shape == (320,)
    assert recorder.has_speech is True
    fake_stream.stop.assert_called_once()
    fake_stream.close.assert_called_once()


def test_audio_recorder_resamples_native_samplerate_fallback() -> None:
    """Verify AudioRecorder falls back to native sample rate and resamples to 16kHz."""
    fake_stream = MagicMock()
    with (
        patch(
            "voice.audio.list_microphones",
            return_value=[MagicMock(name="Mic48k", index=0, default_samplerate=48000.0)],
        ),
        patch(
            "voice.audio.sd.InputStream",
            side_effect=[RuntimeError("16k unsupported"), fake_stream],
        ),
    ):
        recorder = AudioRecorder()
        recorder.start()
        recorder._audio_callback(np.ones((480, 1), dtype=np.float32) * 0.2, 480, None, None)
        audio = recorder.stop()

    # 480 samples at 48kHz (10ms) -> 160 samples at 16kHz
    assert audio.shape == (160,)


def test_local_stt_english_and_empty_or_silent_audio() -> None:
    """Verify Faster-Whisper wrapper transcribes speech and skips silent/empty audio."""
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (
        [SimpleNamespace(text=" Hello Zetro "), SimpleNamespace(text="open status ")],
        SimpleNamespace(language="en"),
    )
    stt = LocalSTT(model_size="base.en", model_instance=mock_model)

    # Empty & silent audio should not invoke Whisper
    assert stt.transcribe(np.array([], dtype=np.float32)) == ""
    assert stt.transcribe(np.zeros(16000, dtype=np.float32)) == ""
    assert mock_model.transcribe.call_count == 0

    # Speech-level audio invokes local Whisper with language='en'
    loud_audio = (np.sin(2 * np.pi * 300 * np.arange(8000) / 16000) * 0.1).astype(np.float32)
    result = stt.transcribe(loud_audio, language="en")
    assert result == "Hello ZETRO open status"
    mock_model.transcribe.assert_called_once()


def test_local_stt_falls_back_to_cpu_on_cuda_runtime_error() -> None:
    """Verify missing cublas/CUDA DLL during transcribe falls back to CPU int8."""
    cuda_model = MagicMock()
    cuda_model.transcribe.side_effect = RuntimeError(
        "Library cublas64_12.dll is not found or cannot be loaded"
    )
    cpu_model = MagicMock()
    cpu_model.transcribe.return_value = (
        [SimpleNamespace(text="CPU fallback works")],
        SimpleNamespace(language="en"),
    )

    stt = LocalSTT(model_size="base.en", model_instance=cuda_model)
    loud_audio = (np.sin(2 * np.pi * 300 * np.arange(8000) / 16000) * 0.1).astype(np.float32)
    with patch.object(stt, "_load_cpu_model", return_value=cpu_model) as mock_cpu_load:
        result = stt.transcribe(loud_audio, language="en")

    assert result == "CPU fallback works"
    mock_cpu_load.assert_called_once()


def test_local_tts_female_voice_sanitization_and_stop() -> None:
    """Verify TTS selects female English voice, sanitizes markdown, and supports stop."""
    cleaned = sanitize_for_speech("Hello **user**! ```python\nprint(1)\n``` [SYS] hidden")
    assert "print(1)" not in cleaned
    assert "[SYS]" not in cleaned
    assert "Hello user!" in cleaned

    mock_engine = MagicMock()
    mock_engine.getProperty.return_value = [
        SimpleNamespace(id="male_id", name="Microsoft David Desktop", gender="male"),
        SimpleNamespace(id="female_id", name="Microsoft Zira Desktop", gender="female"),
    ]
    tts = LocalTTS(engine_factory=lambda: mock_engine)
    assert tts.list_voices()[0] == "Microsoft Zira Desktop"

    spoken = tts.speak("All systems nominal.", speed=1.1, volume=0.8)
    assert spoken is True
    mock_engine.setProperty.assert_any_call("voice", "female_id")
    mock_engine.setProperty.assert_any_call("volume", 0.8)
    mock_engine.say.assert_called_once_with("All systems nominal.")
    mock_engine.runAndWait.assert_called_once()

    tts.stop()
    assert tts._stop_requested is True


def test_voice_preferences_privacy_continuous_listening_off_by_default(tmp_path: Path) -> None:
    """Verify continuous listening is never auto-enabled on startup."""
    prefs_file = tmp_path / "voice_prefs.json"
    save_voice_preferences(
        VoiceSettings(
            voice_enabled=True,
            tts_enabled=True,
            stt_model="small.en",
            continuous_listening_enabled=True,
        ),
        prefs_path=prefs_file,
    )
    loaded = load_voice_preferences(prefs_path=prefs_file)
    assert loaded.stt_model == "small.en"
    assert loaded.continuous_listening_enabled is False


def test_gui_ptt_continuous_listening_gemini_ollama_and_tts(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify Push-to-Talk, Continuous Listening, Gemini/Ollama routing, and TTS."""
    settings = Settings(provider="gemini", db_path=tmp_path / "voice_gui.sqlite3")
    stubs = {
        "gemini": _StubProvider("gemini", "gemini-3.5-flash-lite", reply="Gemini voice reply"),
        "ollama": _StubProvider("ollama", "gemma3:4b", reply="Ollama voice reply"),
    }
    router = AIRouter(settings, providers=stubs)
    memory = MemoryManager(db_path=settings.db_path)
    brain = ZetroBrain(router, memory_manager=memory)

    mock_recorder = MagicMock()
    mock_recorder.is_recording = False
    mock_recorder.has_speech = False
    mock_recorder.silence_duration.return_value = 0.0
    mock_recorder.recording_duration.return_value = 0.0
    mock_stt = MagicMock()
    mock_tts = MagicMock()
    mock_tts.is_speaking = False
    mock_tts.speak.return_value = True

    window = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        voice_settings=VoiceSettings(tts_enabled=True, continuous_listening_enabled=False),
        stt=mock_stt,
        tts=mock_tts,
        recorder=mock_recorder,
        auto_discover=False,
    )

    # Continuous listening starts OFF by default
    assert window._voice.continuous_listening_enabled is False
    assert window.terminal_screen.listen_button.text() == "[ LISTEN: OFF ]"

    # Push-to-Talk start -> stop
    window._on_ptt_clicked()
    mock_recorder.start.assert_called_once()
    assert window.terminal_screen.mic_button.text() == "[ STOP REC ]"

    mock_recorder.is_recording = True
    mock_recorder.stop.return_value = np.ones(8000, dtype=np.float32) * 0.1
    with patch.object(window, "_start_transcription") as mock_transcribe:
        window._on_ptt_clicked()
        mock_recorder.stop.assert_called_once()
        mock_transcribe.assert_called_once()

    # Simulated transcription routes through ZetroBrain (Gemini) & updates history via QThread
    with patch.object(window, "_speak_response") as mock_speak:
        window._on_transcription_finished("Check reactor status")
        if window._thread is not None:
            window._thread.wait(3000)
        qapp.processEvents()

    assert len(memory.get_recent_history()) == 2
    assert mock_speak.called

    # Duplicate TTS prevention for same response object
    resp = ProviderResponse(content="Hello", model="gemma3:4b", provider="ollama")
    window._speak_response(resp)
    if window._tts_thread is not None:
        window._tts_thread.wait(2000)
    qapp.processEvents()
    qapp.processEvents()
    window._speak_response(resp)
    assert mock_tts.speak.call_count == 1
    assert window._tts_thread is None

    # Continuous listening skips capture while TTS is speaking
    window._on_continuous_toggled()
    assert window._voice.continuous_listening_enabled is True
    assert window.terminal_screen.listen_button.text() == "[ STOP LISTENING ]"

    mock_tts.is_speaking = True
    mock_recorder.start.reset_mock()
    window._on_continuous_cycle()
    mock_recorder.start.assert_not_called()

    # Continuous listening stays open without false triggers when no speech yet
    mock_tts.is_speaking = False
    mock_recorder.is_recording = True
    mock_recorder.has_speech = False
    mock_recorder.recording_duration.return_value = 10.0
    with patch.object(window, "_start_transcription") as mock_transcribe:
        window._on_continuous_cycle()
        mock_transcribe.assert_not_called()

    # Continuous listening waits while user is speaking, then executes after 3s silence
    mock_recorder.has_speech = True
    mock_recorder.silence_duration.return_value = 1.5
    mock_recorder.recording_duration.return_value = 5.0
    with patch.object(window, "_start_transcription") as mock_transcribe:
        window._on_continuous_cycle()
        mock_transcribe.assert_not_called()  # Still speaking / < 3s quiet

        mock_recorder.silence_duration.return_value = 3.1
        mock_recorder.stop.return_value = np.ones(8000, dtype=np.float32) * 0.1
        window._on_continuous_cycle()
        mock_transcribe.assert_called_once()  # Executed after 3s silence

    # After TTS finishes, continuous listening automatically resumes
    mock_recorder.is_recording = False
    mock_recorder.start.reset_mock()
    window._on_continuous_cycle()
    mock_recorder.start.assert_called_once()

    window._stop_continuous_listening()
    assert window._voice.continuous_listening_enabled is False
    window.close()
