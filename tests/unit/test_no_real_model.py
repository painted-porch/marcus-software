"""
Unit test for the guard in ``tests/conftest.py``.
"""

import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_the_claude_a_test_finds_is_not_the_real_one(no_real_model: Path) -> None:
    """Otherwise a test that forgets its stand-in spends somebody's subscription."""
    assert shutil.which("claude") == str(no_real_model)
