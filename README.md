# ZETRO — Modular Personal Desktop AI Agent

ZETRO is a modular personal desktop AI assistant being built incrementally in Python for Windows 10.
This repository currently includes **Phase 1 (Foundation)** and **Phase 2 (Dual AI Provider System)** with a terminal-based chat interface supporting both cloud (OpenAI) and local (Ollama) models.

## Project Structure

- `main.py` — Application entry point (`--health-check`, `--provider`, and interactive terminal chat).
- `config/` — Application settings (`settings.py`) and rotating file/console logging (`logging_config.py`).
- `core/` — AI provider router (`router.py`), conversation engine (`brain.py`), and offline health check (`health.py`).
- `providers/` — Interchangeable AI providers:
  - `base_provider.py` — Common interface (`BaseProvider`, `ChatMessage`, `ProviderResponse`, `ProviderError`).
  - `openai_provider.py` — Cloud AI using the official OpenAI Python SDK and Responses API.
  - `ollama_provider.py` — Local AI using Ollama's local HTTP API (`/api/chat`) via Python's standard library.
- `tools/` — Future desktop (PyAutoGUI), browser (Playwright), file, and coding tools.
- `memory/` — Future SQLite persistent memory.
- `security/` — Future permission checks, path restrictions, and confirmation prompts.
- `interface/` — Future PySide6 desktop GUI and voice interface.
- `tests/` — Unit tests (`test_setup.py`, `test_providers.py`, `test_router_brain.py`).
- `logs/` — Application log files (`zetro.log`, ignored by Git).
- `docs/` — Project documentation (`architecture.md`).
- `requirements.txt` — Python dependencies (`python-dotenv`, `pytest`, `openai`).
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

Edit `.env` to choose your default provider (`local` or `cloud`) and configure credentials/models:

```env
ZETRO_PROVIDER=local
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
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

### 5. Cloud AI Setup (OpenAI)

1. Set `OPENAI_API_KEY` in `.env` to your OpenAI API key.
2. Set `ZETRO_PROVIDER=cloud` in `.env` (or pass `--provider cloud` at startup).

---

## Running ZETRO

### Offline Health Check

```powershell
python main.py --health-check
```

### Start Terminal Chat

```powershell
python main.py
```

Override the provider for a single session:

```powershell
python main.py --provider cloud
python main.py --provider local
```

### Terminal Chat Commands

- `/provider cloud` — Switch to the OpenAI cloud provider
- `/provider local` — Switch to the Ollama local provider
- `/clear` — Clear the current session's conversation history
- `/help` — Show available commands
- `exit` or `quit` — Exit ZETRO

---

## Running Tests

All tests run offline using mocks (no real API calls):

```powershell
pytest -v
```
