"""
Put what the planner thought of on a Marcus board.

``make_project`` makes a project from a description, and ``add_to_project`` adds
work to one that is there. Both send Marcus a list of ready-made cards, as any
extension does, and then file on it what belongs to the plan: the designs, on
their finished cards, and what the calls to the language model cost.
"""

import asyncio
import logging
import re
import uuid
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple

from marcus_software.kernel import Board, MarcusClientError
from marcus_software.planner.costs import get_recorder
from marcus_software.planner.nlp_tools import Plan

logger = logging.getLogger(__name__)

#: The kernel contract the planner was written for, the first a server states.
CONTRACT = (5, 0, 0)

#: How the planner signs what it files.
AGENT = "planner"

#: How an agent is to read a document, by the document's role in the design.
GUIDANCE = {
    "interface_contract": (
        "COORDINATION REFERENCE: This artifact defines the interface boundary "
        "between domains. Build the complete, working feature implementation. "
        "Treat this as a constraint on what your code must expose at integration "
        "points — not as your implementation spec."
    ),
    "implementation_spec": (
        "IMPLEMENTATION GUIDE: This artifact provides data shapes and design "
        "patterns. Use it to understand the expected structure and patterns — "
        "adapt as needed for your complete feature."
    ),
}


class Planner(Protocol):
    """Whatever makes a plan; ``NaturalLanguageProjectCreator`` does."""

    async def plan(
        self,
        description: str,
        project_name: str,
        project_root: str,
        options: Optional[Dict[str, Any]] = None,
        names_in_use: Optional[Any] = None,
    ) -> Plan:
        """Turn a description into the cards of a project."""


class NotOnTheBoard(RuntimeError):
    """
    Marcus refused the cards, or would refuse them.

    Parameters
    ----------
    reply : Mapping[str, Any]
        What Marcus said.
    """

    def __init__(self, reply: Mapping[str, Any]) -> None:
        told = reply.get("error") or reply.get("message") or "no reason given"
        if isinstance(told, Mapping):
            told = told.get("message", told)
        super().__init__(f"Marcus refused the cards: {told}")
        self.reply = dict(reply)


def make_project(
    board: Board,
    planner: Planner,
    description: str,
    project_name: str,
    project_root: str,
    options: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Make a project from a description.

    Nothing is on the board when a design could not be written, and no agent
    can be told of the project before its designs are filed: that is up to
    whoever calls this, once it returns.

    Parameters
    ----------
    board : Board
        The Marcus server.
    planner : Planner
        Makes the plan.
    description : str
        What to build.
    project_name : str
        The project's name.
    project_root : str
        Its folder, an absolute path that the server can reach too.
    options : Optional[Mapping[str, Any]]
        ``create_project``'s options. The planner reads its own among them and
        all are sent on.

    Returns
    -------
    Dict[str, Any]
        Marcus's reply to ``create_project``, with ``planned``: what the
        planner knows of the project. ``warnings`` also holds what could not be
        filed, and ``cost`` the calls to the model that are not on record.

    Raises
    ------
    NotOnTheBoard
        When Marcus refuses the project.
    PlanningError
        When there is no plan.
    MarcusClientError
        When Marcus does not answer.
    """
    given = {**(options or {}), "project_root": project_root}
    get_recorder().taken()  # those of a plan that failed are not this project's
    _new_enough(board)
    plan = asyncio.run(planner.plan(description, project_name, project_root, given))
    specs, design_cards = _with_ids(plan)
    reply = board.call(
        "create_project",
        {
            "project_name": project_name,
            "description": description,
            # The way that was taken, which is not always the one asked for.
            "options": {**given, "decomposer": plan.made_by, "tasks": specs},
        },
    )
    if not reply.get("success"):
        raise NotOnTheBoard(reply)
    return _filed(board, str(reply["project_id"]), plan, design_cards, given, reply)


def add_to_project(
    board: Board,
    planner: Planner,
    description: str,
    project_id: str,
    project_root: str,
    options: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Add work to a project by describing it.

    The new cards get the checks the project's other cards have. No first files
    are written, because they could replace what is there.

    Parameters
    ----------
    board : Board
        The Marcus server.
    planner : Planner
        Makes the plan.
    description : str
        What to add.
    project_id : str
        The project's id in Marcus.
    project_root : str
        Its folder, an absolute path that the server can reach too.
    options : Optional[Mapping[str, Any]]
        The planner's options.

    Returns
    -------
    Dict[str, Any]
        Marcus's reply to ``create_tasks``, with ``project_id``, ``planned``
        and ``warnings`` as :func:`make_project` has them.

    Raises
    ------
    NotOnTheBoard
        When Marcus does not know the project or refuses the cards.
    PlanningError
        When there is no plan.
    MarcusClientError
        When Marcus does not answer.
    """
    given = {**(options or {}), "project_root": project_root}
    get_recorder().taken()  # those of a plan that failed are not this project's
    _new_enough(board)
    status = board.call("get_project_status", {"project_id": project_id})
    if not status.get("success"):
        raise NotOnTheBoard(status)
    there = board.call(
        "query_project_history", {"project_id": project_id, "query_type": "tasks"}
    )
    if not there.get("success"):
        raise NotOnTheBoard(there)
    names = [str(card.get("name", "")) for card in there.get("data") or []]
    plan = asyncio.run(
        planner.plan(
            description, _name_of(status), project_root, given, names_in_use=names
        )
    )
    specs, design_cards = _with_ids(plan)
    reply = board.call(
        "create_tasks",
        {
            "task_description": description,
            "project_id": project_id,
            "options": {"tasks": specs},
        },
    )
    if not reply.get("success"):
        raise NotOnTheBoard(reply)
    return _filed(board, project_id, plan, design_cards, given, reply)


def _new_enough(board: Board) -> None:
    """
    Stop when the server is too old for the cards.

    It would refuse them, but only once the model has been paid.
    """
    reply = board.call("ping")
    stated = str(reply.get("contract_version") or "")
    needed = ".".join(map(str, CONTRACT))
    numbers = re.findall(r"\d+", stated)[:3]
    if tuple(map(int, numbers)) < CONTRACT:
        raise NotOnTheBoard(
            {
                "error": f"this planner needs kernel contract {needed}, and the "
                f"server has {stated or 'an older one'}. Update Marcus"
            }
        )


def _name_of(status: Mapping[str, Any]) -> str:
    """Return the name the project was made by; Marcus adds its board's name."""
    return str(status["project"].get("name", "")).removesuffix(" - Main Board")


def _with_ids(plan: Plan) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Give the card of each design an id, by which the design is filed on it.

    Returns
    -------
    Tuple[List[Dict[str, Any]], Dict[str, str]]
        The cards to send, and the id of each design's card by its name.
    """
    ids = {name: f"design-{uuid.uuid4().hex}" for name in plan.designs}
    specs = [
        {**spec, "id": ids[spec["name"]]} if spec["name"] in ids else spec
        for spec in plan.specs
    ]
    return specs, ids


def _filed(
    board: Board,
    project_id: str,
    plan: Plan,
    design_cards: Mapping[str, str],
    options: Mapping[str, Any],
    reply: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    File the designs and the costs, and add to Marcus's reply.

    The cards are on the board by now, so what cannot be filed is a warning and
    not an error.
    """
    warnings = list(reply.get("warnings") or [])
    agent = f"{AGENT}-{project_id}"
    calls = get_recorder().taken()
    documents = f"The documents are in {options['project_root']}/docs."
    # The costs come first, so that no document can keep them off the record.
    try:
        signed = {"agent_id": agent, "name": AGENT, "role": AGENT}
        joined = board.call("register_agent", {**signed, "project_id": project_id})
        if not joined.get("success"):
            raise MarcusClientError(f"register_agent: {joined.get('error')}")
        if calls:
            cost = {"agent_id": agent, "cost": calls, "controller": True}
            if board.call("report_cost", cost).get("success"):
                calls = []
        lost = _file_designs(board, agent, plan, design_cards, options)
        if lost:
            warnings.append(
                "Agents are not pointed to these parts of the project's designs, "
                f"which could not be filed: {', '.join(lost)}. {documents}"
            )
    except MarcusClientError as error:
        logger.error("The plan of %s was not filed: %s", project_id, error)
        warnings.append(
            f"The project's designs could not all be filed: {error}. {documents}"
        )
    if calls:
        warnings.append("What the planning cost is not on record. It is in ``cost``.")
    planned = {
        "strategy": plan.made_by,
        "domain": plan.domain,
        "structural_category": plan.structural_category,
        "detected_tech_stack": plan.detected_tech_stack,
        "intent_fidelity_score": plan.intent_fidelity_score,
        "coverage_before_fill": plan.coverage_before_fill,
        "coverage_after_fill": plan.coverage_after_fill,
        "cards": {
            "written_by_the_model": plan.cards_written,
            "joined_to_another": plan.cards_joined,
            "sent_to_the_board": len(plan.specs),
        },
    }
    told: Dict[str, Any] = {"warnings": warnings} if warnings else {}
    if calls:
        told["cost"] = calls
    return {**reply, "project_id": project_id, **told, "planned": planned}


def _file_designs(
    board: Board,
    agent: str,
    plan: Plan,
    design_cards: Mapping[str, str],
    options: Mapping[str, Any],
) -> List[str]:
    """Record each design's documents and decisions; return what was refused."""
    lost: List[str] = []
    for name, design in plan.designs.items():
        for document in design.get("artifacts", []):
            guidance = GUIDANCE.get(document.get("artifact_role") or "")
            reply = board.call(
                "log_artifact",
                {
                    "task_id": design_cards[name],
                    "filename": document["filename"],
                    "content": document["content"],
                    "artifact_type": document["artifact_type"],
                    "project_root": options["project_root"],
                    "description": document.get("description", ""),
                    "agent_id": agent,
                    **({"guidance": guidance} if guidance else {}),
                },
            )
            if not reply.get("success"):
                lost.append(document["filename"])
        for decision in design.get("decisions", []):
            if not all(decision.get(key) for key in ("what", "why", "impact")):
                continue
            reply = board.call(
                "log_decision",
                {
                    "agent_id": agent,
                    "task_id": design_cards[name],
                    "decision": f"{decision['what']} because {decision['why']}. "
                    f"This affects {decision['impact']}",
                },
            )
            if not reply.get("success"):
                lost.append(f"the decision {decision['what']!r}")
    return lost
