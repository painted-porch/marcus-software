"""
Shared fixture for the integration tests that need a real Marcus kernel server.

A private server is started from a kernel checkout with its language model
switched off and every provider key removed, on a free port, with its own
board and data folder inside pytest's temporary directory. It costs nothing.

Two environment variables say which kernel to start:

``MARCUS_CHECKOUT``
    A ``painted-porch/marcus`` checkout at the release this repository pins
    (see README.md, "Kernel release").
``MARCUS_KERNEL_PYTHON``
    An interpreter with the kernel's dependencies installed. It is a
    different interpreter from the one running these tests, which must not be
    able to import kernel code.

Without them a test that needs the server is skipped on a developer's machine
and fails in CI, where a skipped live check would look like a passed one.
"""

import os
import sys
from pathlib import Path
from typing import Iterator

import pytest
from marcus_toolkit import server as kernel_server

CHECKOUT_VARIABLE = "MARCUS_CHECKOUT"
PYTHON_VARIABLE = "MARCUS_KERNEL_PYTHON"
#: Seconds to wait for the server to answer; a cold CI machine needs most of it.
STARTUP_SECONDS = 120.0

#: Stands in for Claude Code: writes down how it was called, and answers with
#: what the test put in ``ANSWER``. No model is asked.
FAKE_CLAUDE = """#!{python}
import json, os, sys
with open(os.environ["SEEN"], "w") as out:
    json.dump({{"argv": sys.argv[1:], "stdin": sys.stdin.read(), "files": os.listdir()}}, out)
print("A new version is available.")
print(json.dumps({{"type": "result", "is_error": False, "session_id": "s",
    "result": os.environ["ANSWER"], "modelUsage": {{"m": {{"inputTokens": 1, "outputTokens": 1}}}}}}))
"""


@pytest.fixture(scope="module")
def running_kernel(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[kernel_server.ServerUnderTest]:
    """Start one private kernel server for the module and stop it afterwards."""
    checkout = os.environ.get(CHECKOUT_VARIABLE, "")
    python = os.environ.get(PYTHON_VARIABLE, "")
    if not checkout or not python:
        reason = (
            f"set {CHECKOUT_VARIABLE} and {PYTHON_VARIABLE} to run the door "
            "against a real kernel"
        )
        if os.environ.get("CI"):
            pytest.fail(f"{reason}; in CI a skipped live check is a failure")
        pytest.skip(reason)
    run_dir = tmp_path_factory.mktemp("door")
    data_dir = run_dir / "data"
    config_path = run_dir / "config_marcus.json"
    port = kernel_server.free_port()
    kernel_server.write_config(
        config_path,
        port=port,
        project_name="door-check",
        sqlite_db_path=data_dir / "kanban.db",
    )
    under_test = kernel_server.ServerUnderTest(
        Path(checkout).resolve(),
        data_dir,
        config_path,
        port,
        run_dir / "server.log",
        python=python,
    )
    try:
        under_test.start(wait_seconds=STARTUP_SECONDS)
        yield under_test
    finally:
        under_test.stop()


@pytest.fixture
def seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the stand-in for ``claude`` first on the PATH; return where it writes."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "claude").write_text(FAKE_CLAUDE.format(python=sys.executable))
    (folder / "claude").chmod(0o755)
    path = [str(folder), str(Path(sys.executable).parent), os.environ["PATH"]]
    monkeypatch.setenv("PATH", os.pathsep.join(path))
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    return tmp_path / "seen.json"
