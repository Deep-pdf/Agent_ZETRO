# ZETRO Architecture Overview

ZETRO is designed as a modular personal desktop AI agent for Windows 10.
The architecture separates AI reasoning, model routing, tool execution,
memory, security, and the user interface so each layer can be built and
tested independently.

## Package Responsibilities

- `config/`: Environment loading (`settings.py`) and logging (`logging_config.py`).
- `core/`: Agent orchestration, model routing (cloud vs. local), and `health.py`.
- `providers/`: Interchangeable AI provider adapters (OpenAI cloud API and Ollama local LLMs).
- `tools/`: Action modules (desktop automation via PyAutoGUI, browser via Playwright, safe file management, coding helpers).
- `memory/`: SQLite-backed persistent conversation and task memory.
- `security/`: Path allowlisting, permission checks, and user confirmation prompts for destructive actions.
- `interface/`: Future PySide6 native desktop GUI and voice I/O.
- `tests/`: Automated unit and integration tests using `pytest`.
- `logs/`: Rotating application logs (`zetro.log`).
- `docs/`: Architecture notes and user guides.
