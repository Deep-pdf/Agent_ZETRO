"""Application entry point and terminal chat interface for ZETRO."""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys

from config.logging_config import setup_logging
from config.settings import get_settings
from core.brain import ZetroBrain
from core.health import run_health_check
from core.router import AIRouter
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
        choices=("gemini", "openai", "ollama", "cloud", "local"),
        default=None,
        help="Override ZETRO_PROVIDER for this session ('gemini', 'openai', or 'ollama').",
    )
    return parser.parse_args(argv)


def _print_help() -> None:
    """Print available interactive terminal commands."""
    print(
        "\nAvailable commands:\n"
        "  /provider gemini   Switch to Google Gemini cloud model\n"
        "  /provider openai   Switch to OpenAI cloud model\n"
        "  /provider ollama   Switch to Ollama local model\n"
        "  /clear             Clear current session conversation history\n"
        "  /help              Show this help message\n"
        "  exit | quit        Exit ZETRO\n"
    )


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
            print("Conversation history cleared.\n")
            continue

        if lowered.startswith("/provider"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print(
                    f"Active provider: {brain.active_provider_name} "
                    f"(model: {brain.active_model_name}). "
                    "Usage: /provider gemini | /provider openai | /provider ollama\n"
                )
                continue
            try:
                status_msg = brain.switch_provider(parts[1])
                print(f"{status_msg}\n")
            except ProviderError as exc:
                print(f"[Error] {exc}\n")
            continue

        try:
            response = brain.ask(user_input)
            print(f"\nZETRO ({response.provider}:{response.model}) > {response.content}\n")
        except ProviderError as exc:
            print(f"\n[Provider Error] {exc}\n")


def main(argv: list[str] | None = None) -> int:
    """Initialize ZETRO configuration, logging, and run the requested mode."""
    args = parse_args(argv)
    settings = get_settings()
    if args.provider is not None:
        settings = replace(settings, provider=args.provider)

    logger = setup_logging(log_level=settings.log_level, log_dir=settings.log_dir)

    if args.health_check:
        report = run_health_check(settings)
        print(report.format_report())
        return 0 if report.is_healthy else 1

    report = run_health_check(settings)
    if not report.is_healthy:
        print(report.format_report())
        logger.error("Health check failed. Resolve the errors above before starting chat.")
        return 1

    try:
        router = AIRouter(settings)
        brain = ZetroBrain(router)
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
