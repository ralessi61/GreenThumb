"""Pytest configuration and shared fixtures for GreenThumb test suite."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from greenthumb.memory import SessionManager


@pytest.fixture
def session_manager() -> SessionManager:
    """Provide a SessionManager with a tight token budget to verify STM trimming."""
    return SessionManager(max_tokens=80)
