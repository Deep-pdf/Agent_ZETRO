# ZETRO — Modular Personal Desktop AI Agent

ZETRO is a modular personal desktop AI assistant being built incrementally in Python for Windows 10.
This repository currently contains the **project foundation**: directory structure, configuration management, logging, an offline health check, and initial unit tests.

## Project Structure

- `main.py` — Application entry point (`--health-check` and startup verification).
- `config/` — Application settings (`settings.py`) and rotating file/console logging (`logging_config.py`).
- `core/` — Agent orchestration, model routing, and offline health check (`health.py`).
- `providers/` — Future cloud (OpenAI) and local (Ollama) AI provider integrations.
- `tools/` — Future desktop (PyAutoGUI), browser (Playwright), file, and coding tools.
- `memory/` — Future SQLite persistent memory.
- `security/` — Future permission checks, path restrictions, and confirmation prompts.
- `interface/` — Future PySide6 desktop GUI and voice interface.
- `tests/` — Unit and integration tests (`test_setup.py`).
- `logs/` — Application log files (`zetro.log`, ignored by Git).
- `docs/` — Project documentation (`architecture.md`).
- `requirements.txt` — Python dependencies for the current phase.
- `.env.example` — Template for environment variables and API keys.
- `.gitignore` — Excludes `.env`, virtual environments, caches, and logs from Git.

---

## Windows 10 Setup Guide (PowerShell)

Open PowerShell in the project folder (`AI-Agent`) and run the following commands step by step:

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

> **Note:** If PowerShell blocks script execution, run this once for your user account:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional for Foundation)

Copy `.env.example` to `.env` when you are ready to add API keys or customize settings:

```powershell
Copy-Item .env.example .env
```

### 5. Run ZETRO and the Health Check

Run the offline health check:

```powershell
python main.py --health-check
```

Or run the main entry point:

```powershell
python main.py
```

### 6. Run Tests

```powershell
pytest -v
```
