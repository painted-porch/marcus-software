"""
A language model that gives each of the planner's questions one fixed answer.

It stands in for ``LLMAbstraction.analyze``, the one place where the planner
asks. So all of the planner runs, from the description to the cards, for free
and the same way every time. An unknown question is an error: a new one needs
an answer here.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import pytest

from marcus_software.planner.costs import get_recorder
from marcus_software.planner.providers.llm_abstraction import LLMAbstraction

#: What the description below asks for. Id, name, description, parts, size.
FEATURES: List[Tuple[str, str, str, List[str], str]] = [
    ("board", "Card board", "Cards in columns", ["frontend"], "coordinated"),
    ("cards", "Card editing", "Write a card", ["frontend", "api"], "coordinated"),
    ("search", "Search", "Find a card by a word", ["api", "database"], "simple"),
    ("login", "User login", "Log in with a password", ["auth"], "distributed"),
    ("export", "Export", "Download the cards", ["api"], "simple"),
    ("colors", "Dark mode", "A light and a dark look", ["frontend"], "atomic"),
    ("undo", "Undo", "Take back a change", ["frontend"], "simple"),
    ("share", "Sharing", "Share a board by a link", ["api"], "coordinated"),
]
DESCRIPTION = "Plan with cards on a board. People log in, write, search and print."

_ACCOUNTS = ("login", "share", "export")


def _outcome(name: str, action: str, signal: str) -> Dict[str, str]:
    return {
        "id": f"outcome_{name}",
        "action": f"user can {action}",
        "success_signal": signal,
        "scope": "in_scope",
    }


#: The last one has no card of its own, so the planner has to make one.
OUTCOMES = [
    _outcome("find", "find a card by a word in it", "the card is listed"),
    _outcome("print", "print a board", "a page shows every card"),
]


def _domains(prompt: str) -> Any:
    ids = re.findall(r"\(ID: ([^)]+)\)", prompt)
    groups = {
        "Card Management": [i for i in ids if i not in _ACCOUNTS],
        "Accounts": [i for i in ids if i in _ACCOUNTS],
    }
    return {
        "domains": [
            {"name": name, "feature_ids": features, "rationale": "shared data"}
            for name, features in groups.items()
            if features
        ]
    }


def _coverage(prompt: str) -> Any:
    cards = re.findall(r"^- (\S+): (.+?) — ", prompt, re.M)
    return {
        "coverage": {
            f"outcome_{word}": [i for i, name in cards if look in name.lower()]
            for word, look in (("find", "search"), ("print", "print"))
        }
    }


def _contracts(prompt: str) -> Any:
    files = set(re.findall(r"docs/[\w/().-]+interface-contracts\.md", prompt))
    return {
        "tasks": [
            {
                "name": f"Implement part {number}",
                "description": f"Build what {file} describes",
                "responsibility": f"implements the interface in {file}",
                "contract_file": file,
                "product_intent": "People plan together",
                "provides": "the interface",
                "requires": "None",
                "estimated_minutes": 9,
                "acceptance_criteria": ["the interface answers"],
            }
            for number, file in enumerate(sorted(files), 1)
        ]
    }


def _first_files(prompt: str) -> Any:
    names = re.findall(r"^- (Implement [^:\n]+):", prompt, re.M)
    return [{"path": ".gitignore", "content": "__pycache__/\n"}] + [
        {"path": f"src/file_{n}.py", "content": f"# {name}", "task_name": name}
        for n, name in enumerate(names)
    ]


def answer(operation: Optional[str], prompt: str) -> str:
    """
    Answer a question of the planner.

    Parameters
    ----------
    operation : Optional[str]
        What the planner asks it for.
    prompt : str
        The question.

    Returns
    -------
    str
        The answer, as a model would write it.
    """
    answers: Dict[Optional[str], Any] = {
        "decompose_prd": {
            "functionalRequirements": [
                {
                    "id": key,
                    "name": name,
                    "description": description,
                    "affected_components": parts,
                    "complexity": size,
                }
                for key, name, description, parts, size in FEATURES
            ],
            "nonFunctionalRequirements": [
                {"id": "speed", "name": "Fast search", "description": "In a second"}
            ],
            "technicalConstraints": ["python"],
            "confidence": 0.9,
            "detectedTechStack": ["Python"],
        },
        "extract_outcomes": {"outcomes": OUTCOMES},
        "filter_outcomes": {
            "verdicts": {o["id"]: {"verifiable": True} for o in OUTCOMES}
        },
        "discover_domains": _domains(prompt),
        "synthesize_foundation_tasks": {
            "foundation_tasks": [
                {
                    "name": "Project Setup",
                    "description": "The folders and the build",
                    "estimated_hours": 1,
                    "acceptance_criteria": ["the project starts"],
                }
            ]
        },
        "align_foundation_tasks": {
            "foundation_tasks": [
                {
                    "description": "The folders and the build",
                    "acceptance_criteria": ["the project starts"],
                }
            ]
        },
        "outcome_coverage_check": _coverage(prompt),
        "core_feature_mapping": {"core_feature_ids": ["board", "cards", "search"]},
        "outcome_gap_fill": {
            "tasks": [
                {
                    "name": "Implement Printing",
                    "description": "Print every card of a board",
                    "provides": "a print view",
                    "requires": "Card board",
                }
            ]
        },
        "gotcha_enumeration": {
            "gotchas": {"outcome_find": ["A word in capitals finds nothing"]}
        },
        "extract_spec_features": ["card board", "word search"],
        "spec_coverage_confirm": [],
        "generate_contracts": _contracts(prompt),
        "generate_task_detail": "It says what must work, and how anyone sees it.",
        "generate_design_artifact": "# A design\n\nWhat each part offers the others.",
        "generate_design_decisions": [
            {
                "what": "Keep cards in one table",
                "why": "views read it",
                "impact": "search",
            }
        ],
        "generate_project_scaffold": _first_files(prompt),
    }
    if operation not in answers:
        raise AssertionError(f"no answer for {operation!r}: {prompt[:200]}")
    given = answers[operation]
    return given if isinstance(given, str) else json.dumps(given)


def install(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[Optional[str], str]]:
    """
    Put the model in place of the real one, for one test.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Takes it away again.

    Returns
    -------
    List[Tuple[Optional[str], str]]
        What the planner asked, filled while it runs.
    """
    asked: List[Tuple[Optional[str], str]] = []

    async def analyze(
        _: Any, prompt: str, context: Any, *, operation: Optional[str] = None
    ) -> str:
        asked.append((operation, prompt))
        given = answer(operation, prompt)
        with get_recorder().operation_context(operation or ""):
            get_recorder().record_planner_call(
                operation="analyze",
                provider="anthropic",
                model="claude-haiku-4-5",
                input_tokens=100,
                output_tokens=10,
            )
        return given

    monkeypatch.setattr(LLMAbstraction, "analyze", analyze)
    # On for every user, and off in the planner's other tests.
    monkeypatch.setenv("MARCUS_OUTCOME_COVERAGE", "true")
    return asked
