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
from pathlib import Path
from typing import Iterator

import pytest
from marcus_toolkit import server as kernel_server

CHECKOUT_VARIABLE = "MARCUS_CHECKOUT"
PYTHON_VARIABLE = "MARCUS_KERNEL_PYTHON"
#: Seconds to wait for the server to answer; a cold CI machine needs most of it.
STARTUP_SECONDS = 120.0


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
