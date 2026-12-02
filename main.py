"""Application entry point for ZETRO."""

from __future__ import annotations

import argparse
import sys

from config.logging_config import setup_logging
from config.settings import get_settings
from core.health import run_health_check


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ZETRO."""
    parser = argparse.ArgumentParser(
        prog="zetro",
        description="ZETRO - Modular Personal Desktop AI Agent (Foundation)",
    )
    parser.add_argument(
        "--health-check",
        action="store_true",
        help="Run offline configuration and environment health checks and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Initialize ZETRO configuration, logging, and run the requested mode."""
    args = parse_args(argv)
    settings = get_settings()
    logger = setup_logging(log_level=settings.log_level, log_dir=settings.log_dir)

    report = run_health_check(settings)

    if args.health_check:
        print(report.format_report())
        return 0 if report.is_healthy else 1

    logger.info("Starting %s (%s environment)", settings.app_name, settings.environment)
    print(f"{settings.app_name} foundation initialized ({settings.environment}).")
    print(report.format_report())

    if not report.is_healthy:
        logger.error("Health check failed. Resolve the errors above before proceeding.")
        return 1

    logger.info("Health check passed. Ready for incremental module development.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
