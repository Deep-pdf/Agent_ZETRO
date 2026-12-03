"""Shared pytest fixtures for ZETRO."""

from __future__ import annotations

import gc
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Provide a single QApplication instance for all GUI tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app
    app.processEvents()
    gc.collect()
