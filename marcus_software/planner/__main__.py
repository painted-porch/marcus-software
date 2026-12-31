"""
Plan a project, or more work for one, from the command line.

::

    python -m marcus_software.planner --url http://localhost:4298/mcp \\
        --name todo --project-root ~/projects/todo "Build a to-do app"

    python -m marcus_software.planner --url http://localhost:4298/mcp \\
        --add-to <project id> --project-root ~/projects/todo "Add a search page"

The answer is Marcus's reply as JSON, on standard output; the log goes to
standard error. The exit status is 0 when the cards are on the board, 1 when
they are not, and 2 when the call itself was wrong.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from marcus_software.kernel import open_board
from marcus_software.planner import settings
from marcus_software.planner.costs import get_recorder
from marcus_software.planner.nlp_tools import NaturalLanguageProjectCreator
from marcus_software.planner.on_the_board import add_to_project, make_project

logger = logging.getLogger(__name__)

#: The options that take one of a few words.
CHOICES = {
    "complexity": ("prototype", "standard", "enterprise"),
    "deployment": ("none", "internal", "production"),
    "decomposer": ("feature_based", "contract_first"),
}


def _text(value: str) -> str:
    """Return the text, or what is in the file when it begins with ``@``."""
    if not value.startswith("@"):
        return value
    try:
        return Path(value[1:]).expanduser().read_text()
    except OSError as error:
        raise argparse.ArgumentTypeError(f"cannot read {value[1:]}: {error}") from error


def _options(value: str) -> Dict[str, Any]:
    """Return the JSON object the text holds."""
    try:
        options = json.loads(_text(value))
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not JSON: {error}") from error
    if not isinstance(options, dict):
        raise argparse.ArgumentTypeError("not a JSON object")
    for name, words in CHOICES.items():
        if name in options and options[name] not in words:
            raise argparse.ArgumentTypeError(
                f"{name} is {options[name]!r} and not one of {', '.join(words)}"
            )
    return options


def _arguments(given: Optional[List[str]]) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m marcus_software.planner",
        description="Turn a description into cards on a Marcus board.",
    )
    parser.add_argument(
        "description", type=_text, help="what to build, or @FILE to read it from a file"
    )
    parser.add_argument("--url", required=True, help="the Marcus server's MCP address")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--name", help="make a new project of this name")
    target.add_argument(
        "--add-to", metavar="PROJECT_ID", help="add the work to this project"
    )
    parser.add_argument(
        "--project-root", required=True, help="the project's folder", type=Path
    )
    parser.add_argument(
        "--options",
        type=_options,
        default={},
        help="create_project's options, a JSON object or @FILE",
    )
    parser.add_argument(
        "--config",
        help="Marcus's configuration file, whose ai section names the language model",
    )
    arguments = parser.parse_args(given)
    if not arguments.description.strip():
        parser.error("the description is empty")
    return arguments


def main(given: Optional[List[str]] = None) -> int:
    """
    Plan, and put the cards on the board.

    Parameters
    ----------
    given : Optional[List[str]]
        The arguments; those of the process when None.

    Returns
    -------
    int
        The exit status.
    """
    arguments = _arguments(given)
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    root = arguments.project_root.expanduser().absolute()
    try:
        settings.load(arguments.config)
        root.mkdir(parents=True, exist_ok=True)
        board = open_board(arguments.url)
        planner = NaturalLanguageProjectCreator(
            arguments.options.get("complexity", "standard")
        )
        if arguments.name:
            reply = make_project(
                board,
                planner,
                arguments.description,
                arguments.name,
                str(root),
                arguments.options,
            )
        else:
            reply = add_to_project(
                board,
                planner,
                arguments.description,
                arguments.add_to,
                str(root),
                arguments.options,
            )
    except Exception as error:  # noqa: BLE001 - whoever asked reads JSON
        logger.exception("The cards are not on the board")
        # There is no project to charge the calls to a model to.
        told = {"success": False, "error": str(error), "cost": get_recorder().taken()}
        print(json.dumps(told, indent=2))
        return 1
    print(json.dumps(reply, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
