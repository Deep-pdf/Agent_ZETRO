# ZETRO — Modular Personal Desktop AI Agent

ZETRO is a modular personal desktop AI assistant being built incrementally in Python for Windows 10.
This repository currently includes **Phase 1 (Foundation)** and **Phase 2 (Dual AI Provider System)** with a terminal-based chat interface supporting both cloud (OpenAI) and local (Ollama) models.

## Project Structure

- `main.py` — Application entry point (`--health-check`, `--provider`, and interactive terminal chat).
- `config/` — Application settings (`settings.py`) and rotating file/console logging (`logging_config.py`).
- `core/` — AI provider router (`router.py`), conversation engine (`brain.py`), and offline health check (`health.py`).
- `providers/` — Interchangeable AI providers:
  - `base_provider.py` — Common interface (`BaseProvider`, `ChatMessage`, `ProviderResponse`, `ProviderError`).
  - `gemini_provider.py` — Cloud AI using Google's official `google-genai` Python SDK.
  - `openai_provider.py` — Cloud AI using the official OpenAI Python SDK and Responses API.
  - `ollama_provider.py` — Local AI using Ollama's local HTTP API (`/api/chat`) via Python's standard library.
- `tools/` — Future desktop (PyAutoGUI), browser (Playwright), file, and coding tools.
- `memory/` — Local SQLite persistent memory (`sqlite_store.py`, `manager.py`, and `zetro_memory.sqlite3`).
- `security/` — Future permission checks, path restrictions, and confirmation prompts.
- `interface/` — Fallout-inspired Pip-Boy & RobCo PySide6 desktop GUI (`app.py`, `main_window.py`, `screens.py`, `crt_effects.py`, `worker.py`, `theme.py`).
- `tests/` — Unit tests (`test_setup.py`, `test_providers.py`, `test_router_brain.py`, `test_memory.py`, `test_gui.py`).
- `logs/` — Application log files (`zetro.log`, ignored by Git).
- `docs/` — Project documentation (`architecture.md`).
- `requirements.txt` — Python dependencies (`python-dotenv`, `pytest`, `openai`, `google-genai`, `PySide6`, `faster-whisper`, `sounddevice`, `numpy`, `pyttsx3`).
- `voice/` — Local Voice Assistant (`audio.py`, `stt.py`, `tts.py`, `config.py`).
- `.env.example` — Template for environment variables and API keys.
- `.gitignore` — Excludes `.env`, virtual environments, caches, and logs from Git.

---

## Windows 10 Setup Guide (PowerShell)

Open PowerShell in the project folder (`AI-Agent`) and run the following commands:

### 1. Create & Activate the Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **Note:** If PowerShell blocks script execution, run this once for your user account:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` (never commit `.env` to Git):

```powershell
Copy-Item .env.example .env
```

Edit `.env` to choose your default provider (`ollama`, `openai`, or `gemini`) and configure credentials/models:

```env
ZETRO_PROVIDER=ollama
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

### 4. Local AI Setup (Ollama)

1. Download and install Ollama for Windows from [ollama.com](https://ollama.com).
2. Pull a model suitable for 6 GB VRAM (e.g., `llama3.2` or `qwen2.5:7b`):
   ```powershell
   ollama pull llama3.2
   ```
3. Ensure Ollama is running (starts automatically on Windows, or run `ollama serve`).

### 5. Cloud AI Setup (OpenAI / Google Gemini)

- **OpenAI:** Set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env`, then set `ZETRO_PROVIDER=openai` (or pass `--provider openai`).
- **Google Gemini:** Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`, then set `ZETRO_PROVIDER=gemini` (or pass `--provider gemini`).

---

## Running ZETRO

### Offline Health Check

```powershell
python main.py --health-check
```

### Start Desktop GUI (PySide6)

If you haven't installed `PySide6` yet, install it with:

```powershell
pip install -r requirements.txt
```

Launch the ZETRO RobCo/Pip-Boy desktop GUI (`[ STATUS ]`, `[ TERMINAL ]`, `[ MEMORY ]`, `[ MODULES ]`, `[ SETTINGS ]`):

```powershell
python main.py --gui
```

### Voice Assistant Mode (Local STT & TTS)

- **Push-to-Talk:** Click `[ MIC ]` on the Terminal screen to record, and click `[ STOP REC ]` to transcribe locally with Faster-Whisper (`base.en` by default) and send to ZETRO.
- **Continuous Listening:** Disabled by default for privacy. Click `[ LISTEN: OFF ]` to enable and `[ STOP LISTENING ]` to stop.
- **Voice Output:** Uses local Windows SAPI5 TTS (`pyttsx3`) with a female English voice (`Microsoft Zira Desktop`) by default. Use `[ STOP VOICE ]` or `[ MUTE: OFF ]` anytime, and customize voice, speed, volume, microphone, and Whisper model in `[ SETTINGS ]`.

### Start Terminal Chat

```powershell
python main.py
```

Override the provider for a single session:

```powershell
python main.py --provider gemini
python main.py --provider openai
python main.py --provider ollama
```

### Terminal Chat Commands

- `/provider gemini` — Switch to the Google Gemini cloud provider
- `/provider openai` — Switch to the OpenAI cloud provider
- `/provider ollama` — Switch to the Ollama local provider
- `/memory` — Show saved user memories
- `/remember <text>` — Save an explicit fact or preference to memory
- `/forget <id>` — Delete a saved memory (prompts for confirmation)
- `/history [n]` — Show recent persisted conversation history
- `/clearhistory` — Clear persisted conversation history (keeps saved memories)
- `/clear` — Clear the current session's conversation buffer
- `/help` — Show available commands
- `exit` or `quit` — Exit ZETRO

### Persistent Memory Database

ZETRO stores conversation history and explicit user memories locally using SQLite at:

```text
memory/zetro_memory.sqlite3
```

You can override this path in `.env` with `ZETRO_DB_PATH`. Database files (`*.sqlite3`) are excluded from Git by `.gitignore`.

---

## Running Tests

All tests run offline using mocks (no real API calls):

```powershell
pytest -v
```
