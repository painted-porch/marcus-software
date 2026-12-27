"""
What every test here gets.
"""

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def no_real_model(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """
    Put a ``claude`` that fails first on the PATH.

    The review runs whatever ``claude`` it finds, and on a developer's machine
    that is the real one, which spends their subscription. A test that wants an
    answer puts its own stand-in before this one (``seen`` in
    ``tests/integration/conftest.py``).
    """
    folder = tmp_path_factory.mktemp("no-model")
    program = folder / "claude"
    program.write_text("#!/bin/sh\necho 'a test asked a real model' >&2\nexit 97\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(folder), os.environ["PATH"]]))
    return program
