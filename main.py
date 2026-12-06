"""Application entry point and terminal chat interface for ZETRO."""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys

from config.config_manager import ConfigManager
from config.logging_config import setup_logging
from config.settings import get_settings
from core.brain import ZetroBrain
from core.health import run_health_check
from core.router import AIRouter
from memory.manager import MemoryManager
from providers.base_provider import ProviderError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ZETRO."""
    parser = argparse.ArgumentParser(
        prog="zetro",
        description="ZETRO - Modular Personal Desktop AI Agent",
    )
    parser.add_argument(
        "--health-check",
        action="store_true",
        help="Run offline configuration and environment health checks and exit.",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "gemini", "openai", "groq", "ollama", "cloud", "local"),
        default=None,
        help="Override ZETRO_PROVIDER for this session.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the PySide6 desktop GUI instead of terminal chat.",
    )
    return parser.parse_args(argv)


def _print_help() -> None:
    """Print available interactive terminal commands."""
    print(
        "\nAvailable commands:\n"
        "  /provider auto     Enable automatic task-based routing (Ollama / Gemini)\n"
        "  /provider gemini   Switch to Google Gemini cloud model\n"
        "  /provider openai   Switch to OpenAI cloud model\n"
        "  /provider groq     Switch to Groq cloud model\n"
        "  /provider ollama   Switch to Ollama local model\n"
        "  /memory            Show saved user memories\n"
        "  /remember <text>   Save a fact or preference to memory\n"
        "  /forget <id>       Delete a saved memory (asks for confirmation)\n"
        "  /history [n]       Show recent conversation history\n"
        "  /clearhistory      Clear persisted conversation history (keeps memories)\n"
        "  /clear             Clear current session conversation buffer\n"
        "  /help              Show this help message\n"
        "  exit | quit        Exit ZETRO\n"
    )


def _confirm_action(prompt_text: str) -> bool:
    """Prompt the user for explicit y/N confirmation."""
    try:
        answer = input(prompt_text).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes"}


def _handle_memory_command(user_input: str, brain: ZetroBrain) -> bool:
    """Handle memory and history slash commands. Returns True if handled."""
    lowered = user_input.lower()
    memory = brain.memory_manager

    if lowered == "/memory":
        if memory is None:
            print("Persistent memory is not enabled.\n")
            return True
        memories = memory.list_memories(limit=50)
        if not memories:
            print("No saved memories yet. Use '/remember <fact>' to save one.\n")
            return True
        print("\nSaved Memories:")
        for mem in memories:
            print(f"  [{mem.id}] ({mem.category}) {mem.content} [updated: {mem.updated_at}]")
        print()
        return True

    if lowered == "/remember" or lowered.startswith("/remember "):
        if memory is None:
            print("Persistent memory is not enabled.\n")
            return True
        parts = user_input.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            print("Usage: /remember <fact or preference>\n")
            return True
        try:
            record, created = memory.save_memory(parts[1])
            status = "Saved memory" if created else "Memory already exists (refreshed timestamp)"
            print(f"{status} [#{record.id}]: {record.content}\n")
        except ValueError as exc:
            print(f"[Memory Refused] {exc}\n")
        return True

    if lowered == "/forget" or lowered.startswith("/forget "):
        if memory is None:
            print("Persistent memory is not enabled.\n")
            return True
        parts = user_input.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            print("Usage: /forget <memory_id>  (use /memory to see IDs)\n")
            return True
        mem_id = int(parts[1].strip())
        target = memory.get_memory(mem_id)
        if target is None:
            print(f"Memory #{mem_id} not found.\n")
            return True
        print(f"Memory #{target.id}: {target.content}")
        if _confirm_action(f"Delete memory #{target.id}? [y/N]: "):
            memory.delete_memory(target.id)
            print(f"Deleted memory #{target.id}.\n")
        else:
            print("Deletion cancelled.\n")
        return True

    if lowered == "/history" or lowered.startswith("/history "):
        if memory is None:
            print("Persistent memory is not enabled.\n")
            return True
        parts = user_input.split(maxsplit=1)
        limit = 20
        if len(parts) == 2 and parts[1].strip().isdigit():
            limit = max(1, min(int(parts[1].strip()), 100))
        turns = memory.get_recent_history(limit=limit)
        if not turns:
            print("No saved conversation history yet.\n")
            return True
        print(f"\nRecent Conversation History (last {len(turns)}):")
        for turn in turns:
            label = "You" if turn.role == "user" else "ZETRO"
            print(f"  [{turn.created_at}] {label}: {turn.content}")
        print()
        return True

    if lowered == "/clearhistory":
        if _confirm_action(
            "Clear all persisted conversation history (saved memories will be kept)? [y/N]: "
        ):
            removed = brain.clear_persisted_history()
            print(f"Cleared conversation history ({removed} record(s) removed).\n")
        else:
            print("Clear history cancelled.\n")
        return True

    return False


def run_terminal_chat(brain: ZetroBrain) -> int:
    """Run the interactive terminal chat loop."""
    print(
        f"ZETRO Terminal Chat | Provider: {brain.active_provider_name} "
        f"| Model: {brain.active_model_name}"
    )
    print("Type your message, '/help' for commands, or 'exit' / 'quit' to leave.\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting ZETRO. Goodbye.")
            return 0

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"exit", "quit"}:
            print("Exiting ZETRO. Goodbye.")
            return 0

        if lowered == "/help":
            _print_help()
            continue

        if lowered == "/clear":
            brain.clear_history()
            print("Session conversation buffer cleared.\n")
            continue

        if _handle_memory_command(user_input, brain):
            continue

        if lowered.startswith("/settings"):
            parts = user_input.split()
            sub = parts[1].lower() if len(parts) > 1 else "show"
            if sub == "show":
                print(
                    f"Provider: {brain.active_provider_name} | Model: {brain.active_model_name}\n"
                )
            elif sub == "validate":
                errs = brain.router._settings.validate()
                print(("Settings valid.\n") if not errs else ("Invalid: " + "; ".join(errs) + "\n"))
            continue

        if lowered.startswith("/model"):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 2 or parts[1].lower() == "show":
                print(f"Active model: {brain.active_model_name} (provider: {brain.active_provider_name})\n")
                continue
            if parts[1].lower() == "set" and len(parts) >= 3:
                new_model = parts[2].strip()
                cm = ConfigManager()
                if brain.active_provider_name == "auto":
                    print("[Error] Cannot set model while provider is 'auto'.\n")
                    continue
                cm.set_model(brain.active_provider_name, new_model)
                brain.update_router(AIRouter(cm.to_settings()))
                print(f"Model set to '{new_model}' for {brain.active_provider_name}.\n")
                continue

        if lowered.startswith("/provider"):
            parts = user_input.split()
            if len(parts) < 2 or parts[1].lower() == "status":
                print(
                    f"Active provider: {brain.active_provider_name} "
                    f"(model: {brain.active_model_name}).\n"
                )
                continue
            if parts[1].lower() == "list":
                print("Supported providers: auto, gemini, openai, groq, ollama\n")
                continue
            target = parts[2] if (parts[1].lower() == "set" and len(parts) >= 3) else parts[1]
            try:
                status_msg = brain.switch_provider(target)
                ConfigManager().set_provider(brain.active_provider_name)
                print(f"{status_msg}\n")
            except (ProviderError, ValueError) as exc:
                print(f"[Error] {exc}\n")
            continue

        try:
            response = brain.ask(user_input)
            if response.routing_reason and brain.active_provider_name == "auto":
                print(f"\n[Route] {response.routing_reason}")
            print(f"\nZETRO ({response.provider}:{response.model}) > {response.content}\n")
        except ProviderError as exc:
            print(f"\n[Provider Error] {exc}\n")


def main(argv: list[str] | None = None) -> int:
    """Initialize ZETRO configuration, logging, memory, and run the requested mode."""
    args = parse_args(argv)
    cm = ConfigManager()
    settings = cm.to_settings()
    if args.provider is not None:
        settings = replace(settings, provider=args.provider)

    logger = setup_logging(log_level=settings.log_level, log_dir=settings.log_dir)

    if args.health_check:
        report = run_health_check(settings, verify_connectivity=True)
        print(report.format_report())
        return 0 if report.is_healthy else 1

    if args.gui:
        from interface.app import launch_gui

        return launch_gui(
            settings=settings if args.provider is not None else None,
            config_manager=cm,
        )

    report = run_health_check(settings, verify_connectivity=True)
    if not report.is_healthy:
        print(report.format_report())
        logger.error("Health check failed. Resolve the errors above before starting chat.")
        return 1

    memory_manager: MemoryManager | None = None
    try:
        memory_manager = MemoryManager(db_path=settings.db_path)
    except Exception as exc:
        logger.warning(
            "Could not initialize persistent memory (%s); continuing without memory.",
            type(exc).__name__,
        )

    try:
        router = AIRouter(settings)
        brain = ZetroBrain(router, memory_manager=memory_manager)
    except ProviderError as exc:
        logger.error("Failed to initialize AI router: %s", exc)
        print(f"[Configuration Error] {exc}")
        return 1

    logger.info(
        "Starting %s chat (provider=%s, model=%s)",
        settings.app_name,
        brain.active_provider_name,
        brain.active_model_name,
    )
    return run_terminal_chat(brain)


if __name__ == "__main__":
    sys.exit(main())
