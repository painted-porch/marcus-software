"""
The extension reaches Marcus through one module, and only through the toolkit.

ADR-0013 (painted-porch/marcus) says an extension reaches the kernel the same
way every other client does: over MCP, through ``marcus-toolkit``, against a
tagged kernel release. This repository receives code that used to live inside
the kernel and called it directly, so the rule needs a test that fails the
moment a moved module still reaches for kernel code.

The guard has three parts. No file in the package or its tests imports the
kernel's own packages. Only ``marcus_software/kernel.py`` imports
``marcus_toolkit``, so the dependency is auditable in one place. And
``kernel.py`` takes exactly the declared names from it.

What the guard covers, and what it deliberately does not: it walks every
``.py`` file inside the package directory, subpackages included, because
those are the modules importable as ``marcus_software.<name>``. A ``.py``
file beside ``pyproject.toml`` is outside its view on purpose and is named as
a packaging mistake by ``test_no_stray_module_beside_the_package``.
"""

import ast
import importlib
import pkgutil
from pathlib import Path
from typing import Dict, Set

import pytest

import marcus_software
from marcus_software import kernel

pytestmark = pytest.mark.unit

PACKAGE_DIR = Path(marcus_software.__file__).parent
#: The repository root, holding ``pyproject.toml``, the package and the tests.
REPO_DIR = PACKAGE_DIR.parent
#: The top-level names a Marcus kernel installs. Importing either is importing
#: kernel code.
KERNEL_PACKAGES = ("src", "marcus_mcp")
#: The whole surface: the toolkit's MCP client, the error it raises, and its
#: pull-loop agent shell (the verifier, painted-porch/marcus#964). A later step
#: that needs more of the toolkit adds the name here, in the same pull request
#: that starts using it.
DECLARED: Dict[str, Set[str]] = {
    "marcus_toolkit.client": {"MarcusClientError", "MarcusMCPClient"},
    "marcus_toolkit.agent": {"BoardAgent"},
}


def _imports(path: Path, prefix: str) -> Dict[str, Set[str]]:
    """Map each imported module under ``prefix`` to the names taken from it.

    Parameters
    ----------
    path : Path
        A Python source file.
    prefix : str
        A top-level package name, for example ``marcus_toolkit``.

    Returns
    -------
    Dict[str, Set[str]]
        Module name to the names imported from it; ``{"*"}`` for a plain
        ``import module``. Imports inside functions are found too.
    """
    found: Dict[str, Set[str]] = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == prefix or node.module.startswith(prefix + "."):
                found.setdefault(node.module, set()).update(a.name for a in node.names)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == prefix or alias.name.startswith(prefix + "."):
                    found.setdefault(alias.name, set()).add("*")
    return found


class TestOneDoorToMarcus:
    """Every Marcus import goes through ``kernel.py``, and only the declared ones."""

    def test_nothing_imports_kernel_code(self) -> None:
        """Nothing in the package or its tests imports the kernel's packages.

        Subpackages are walked too. Dynamic imports
        (``importlib.import_module``) are outside an import guard's reach;
        the CI ``checks`` job closes that gap by running every test in an
        environment where kernel code cannot be imported at all.
        """
        files = list(PACKAGE_DIR.rglob("*.py")) + list(REPO_DIR.glob("tests/**/*.py"))
        offenders = {
            str(p.relative_to(REPO_DIR)): found
            for p in files
            for found in [
                {k: v for name in KERNEL_PACKAGES for k, v in _imports(p, name).items()}
            ]
            if found
        }

        assert offenders == {}

    def test_no_module_but_kernel_imports_the_toolkit(self) -> None:
        """A second import site is a side door; the guard names it."""
        offenders = {
            str(p.relative_to(PACKAGE_DIR)): _imports(p, "marcus_toolkit")
            for p in PACKAGE_DIR.rglob("*.py")
            if p != PACKAGE_DIR / "kernel.py" and _imports(p, "marcus_toolkit")
        }

        assert offenders == {}

    def test_kernel_imports_exactly_the_declared_surface(self) -> None:
        """The README's list and the code agree."""
        assert _imports(PACKAGE_DIR / "kernel.py", "marcus_toolkit") == DECLARED

    def test_kernel_exports_what_the_modules_use(self) -> None:
        """Every name in ``__all__`` resolves."""
        missing = [name for name in kernel.__all__ if not hasattr(kernel, name)]

        assert missing == []

    def test_every_module_imports(self) -> None:
        """Packaging smoke test: each module loads with no kernel installed."""
        loaded = [
            importlib.import_module(info.name).__name__
            for info in pkgutil.walk_packages([str(PACKAGE_DIR)], "marcus_software.")
        ]

        assert "marcus_software.kernel" in loaded

    def test_nothing_on_the_surface_is_private(self) -> None:
        """The surface names the toolkit's public API only."""
        private = sorted(
            name for names in DECLARED.values() for name in names if name[0] == "_"
        )

        assert private == []

    def test_no_stray_module_beside_the_package(self) -> None:
        """No ``.py`` file sits beside ``pyproject.toml``, where no guard looks."""
        strays = sorted(p.name for p in REPO_DIR.glob("*.py"))

        assert strays == []
