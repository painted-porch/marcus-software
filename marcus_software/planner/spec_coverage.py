"""
Spec Coverage Check for Marcus Task Decomposition.

After task decomposition, verifies that all features mentioned in the
project specification have at least one corresponding task. Synthesizes
gap tasks for uncovered features so agents are aware of missing scope.

Background
----------
Dashboard-v88 post-mortem: Marcus's LLM decomposer silently dropped
the "5-day forecast" feature from the project spec. No task was generated,
no agent knew it was in scope, and the feature shipped entirely missing.
UD1 wrote .forecast-card CSS as a hint, but with no task, no agent built
the component. Epictetus rated Completeness 2.0/5 (D).

Design
------
1. extract_spec_features   — LLM call to pull feature phrases from spec.
2. _llm_confirm_uncovered  — LLM semantic-coverage judgment: which features
   does no task actually deliver? (issue #666). The ``find_uncovered_features``
   keyword scan is kept only as a non-fatal fallback when this call fails.
3. _fit_missing            — LLM call, only when something is missing: which
   planned cards does the feature use, and when is it done?
4. check_spec_coverage     — orchestrates 1-3 and returns gap Task objects.

Gap tasks are labeled ``spec_gap`` so Cato and agents can distinguish them
from normal decomposed tasks. They are inserted into safe_tasks before
board creation so all agents see them.
"""

import json
import logging
import textwrap
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from marcus_software.planner.models import Priority, Task, TaskStatus
from marcus_software.planner.one_card_per_domain import JOINING

logger = logging.getLogger(__name__)


async def _llm_extract_features(description: str) -> str:
    """
    Call LLM to extract feature phrases from a project description.

    Parameters
    ----------
    description : str
        Raw project specification text.

    Returns
    -------
    str
        Raw LLM response (expected to be a JSON array of feature strings).
    """
    from marcus_software.planner.providers.llm_abstraction import LLMAbstraction

    llm = LLMAbstraction()

    class _Ctx:
        max_tokens = 512

    prompt = (
        "You are a project manager analyzing a software specification.\n\n"
        "Extract ALL distinct user-facing features from this spec. "
        "Return ONLY a JSON array of short feature phrases "
        "(2-5 words each). Be exhaustive — do not skip features.\n\n"
        "Project spec:\n"
        f"{description}\n\n"
        'Return ONLY valid JSON like: ["feature one", "feature two", ...]'
    )

    response = await llm.analyze(prompt, _Ctx(), operation="extract_spec_features")
    return str(response)


async def extract_spec_features(description: str) -> List[str]:
    """
    Extract feature phrases from a project description via LLM.

    Parameters
    ----------
    description : str
        Project specification text.

    Returns
    -------
    List[str]
        Feature phrases (e.g. ["5-day forecast", "animated clock"]).
        Returns empty list on any failure — non-fatal.
    """
    try:
        raw = await _llm_extract_features(description)
        # Find the JSON array in the response
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            logger.warning("[spec_coverage] LLM response missing JSON array")
            return []
        parsed: Any = json.loads(raw[start:end])
        if not isinstance(parsed, list):
            return []
        return [str(f) for f in parsed if f]
    except Exception as exc:
        logger.warning(f"[spec_coverage] extract_spec_features failed: {exc}")
        return []


def find_uncovered_features(
    features: List[str],
    tasks: List[Task],
) -> List[str]:
    """
    Identify features that have no matching task.

    Coverage is determined by case-insensitive substring matching of each
    feature word against task names and descriptions. A feature is covered
    if ANY significant word (length > 3) in the feature phrase appears in
    ANY task's name or description.

    Parameters
    ----------
    features : List[str]
        Feature phrases extracted from the spec.
    tasks : List[Task]
        Decomposed task objects to check coverage against.

    Returns
    -------
    List[str]
        Feature phrases with zero task coverage.
    """
    if not features:
        return []

    # Build search corpus: all task names and descriptions lowercased
    corpus = " ".join(f"{t.name} {t.description}".lower() for t in tasks)

    uncovered: List[str] = []
    for feature in features:
        feature_lower = feature.lower()
        # Significant words: length > 3, not common stopwords
        stopwords = {
            "with",
            "from",
            "that",
            "this",
            "have",
            "will",
            "been",
            "their",
            "there",
            "when",
            "where",
            "which",
            "using",
            "based",
        }
        words = [w for w in feature_lower.split() if len(w) > 3 and w not in stopwords]
        if not words:
            continue

        # Feature is covered if ANY significant word appears in corpus
        covered = any(word in corpus for word in words)
        if not covered:
            uncovered.append(feature)

    return uncovered


async def _llm_confirm_uncovered(
    features: List[str],
    tasks: List[Task],
) -> Optional[List[str]]:
    """Use one LLM call to find spec features that no task actually delivers.

    Keyword matching (:func:`find_uncovered_features`) judges coverage by
    whether a feature's words appear as substrings in the task text, which
    is wrong in both directions: a shared generic word ("game") marks
    "game restart" covered even when no task restarts the game (the #666
    false negative — the snake game shipped without restart), and a feature
    with no shared word ("browser playability") is marked uncovered even
    when a "rendering" task delivers it (the #637 false positive — a
    spurious build). Because every uncovered feature becomes a full agent
    build, this judgment must be semantic, not lexical. It is
    domain-agnostic: it reads whatever tasks exist and asks, per feature,
    whether any task delivers it.

    Parameters
    ----------
    features : List[str]
        Feature phrases extracted from the spec.
    tasks : List[Task]
        Current task list to judge coverage against.

    Returns
    -------
    Optional[List[str]]
        The features no task delivers (a subset of ``features``), or
        ``None`` on any failure so the caller can fall back to the keyword
        scan and the pipeline stays non-fatal.
    """
    if not features:
        return []

    from marcus_software.planner.providers.llm_abstraction import LLMAbstraction

    llm = LLMAbstraction()

    class _Ctx:
        max_tokens = 1024

    def _task_line(t: Task) -> str:
        line = f"- {t.name}: {t.description}"
        # Include criteria so a feature that outcome coverage already rolled
        # into a task's completion/acceptance criteria (#607/#611) is seen as
        # covered here -- prevents a duplicate-task double-fire (#665/#666).
        criteria = list(getattr(t, "acceptance_criteria", None) or []) + list(
            getattr(t, "completion_criteria", None) or []
        )
        if criteria:
            line += "\n    delivers: " + "; ".join(str(c) for c in criteria)
        return line

    task_lines = "\n".join(_task_line(t) for t in tasks)
    feature_lines = "\n".join(f"- {f}" for f in features)
    prompt = (
        "You are reviewing whether a software project's task list covers "
        "every feature its specification promises.\n\n"
        "FEATURES (from the spec):\n"
        f"{feature_lines}\n\n"
        "TASKS (the planned work):\n"
        f"{task_lines or '(no tasks)'}\n\n"
        "For each feature, decide whether at least one task would, when "
        "completed, actually deliver it. Judge by meaning, not by shared "
        "words: a task can cover a feature with entirely different wording, "
        "and merely sharing a word does not mean it delivers the feature. "
        "Return ONLY a JSON array of the feature strings that NO task "
        "delivers, copied verbatim from the FEATURES list. Return [] if "
        'every feature is delivered.\nExample: ["game restart", "export csv"]'
    )

    try:
        raw = str(await llm.analyze(prompt, _Ctx(), operation="spec_coverage_confirm"))
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            logger.warning("[spec_coverage] coverage LLM response missing JSON array")
            return None
        parsed: Any = json.loads(raw[start:end])
        if not isinstance(parsed, list):
            return None
        # Only keep features that were actually in the input — guards
        # against the model inventing or paraphrasing strings.
        feature_set = set(features)
        return [str(f) for f in parsed if str(f) in feature_set]
    except Exception as exc:
        logger.warning(f"[spec_coverage] _llm_confirm_uncovered failed: {exc}")
        return None


@dataclass
class _Fit:
    """How a missing feature fits in with the planned cards."""

    uses: List[Task]
    criteria: List[str]


def _builders_cards(tasks: List[Task]) -> List[Task]:
    """Return the cards that build a part of the product.

    Not the shared ones, which every card waits for anyway, not the planner's
    own designs, and not what joins the parts, which comes last.
    """
    return [
        task
        for task in tasks
        if task.source_type not in ("pre_fork_synthesis", "bundled_design", JOINING)
        and "design" not in (task.labels or [])
    ]


async def _fit_missing(
    description: str, missing: List[str], tasks: List[Task]
) -> Dict[str, _Fit]:
    """
    Ask which planned cards each missing feature uses, and when it is done.

    A command line or a screen calls what the other cards build. Its card was
    offered at once, so its builder wrote those parts again
    (painted-porch/marcus#1196).

    It is a question of its own, asked only when something is missing. The one
    that finds out what is missing stays as it is: a question that asks for
    more answers the first part differently (painted-porch/marcus#1197).

    Parameters
    ----------
    description : str
        The project's description.
    missing : List[str]
        The features that no card delivers.
    tasks : List[Task]
        The planned cards.

    Returns
    -------
    Dict[str, _Fit]
        For every missing feature. One the model says nothing usable of waits
        for every builder's card: a late start costs less than double work.
    """
    from marcus_software.planner.providers.llm_abstraction import LLMAbstraction

    class _Ctx:
        max_tokens = 1024

    builders = _builders_cards(tasks)
    fits = {
        feature: _Fit(
            uses=list(builders),
            criteria=[f"{feature} works as the project description says"],
        )
        for feature in missing
    }
    listed = "\n".join(f"- {task.name}: {_delivers(task)}" for task in builders)
    prompt = (
        "A software project is planned as cards that several agents build in "
        "parallel. These features of its description were forgotten and get a "
        "card of their own now.\n\n"
        f"PROJECT DESCRIPTION:\n{description}\n\n"
        "PLANNED CARDS:\n"
        f"{listed or '(none)'}\n\n"
        "FORGOTTEN FEATURES:\n"
        + "\n".join(f"- {feature}" for feature in missing)
        + "\n\n"
        "For each forgotten feature say:\n"
        "- uses: the planned cards whose finished work it has to call or show. "
        "A command line, a screen or an API uses the cards that do the work "
        "behind it. A feature that stands alone uses none.\n"
        "- acceptance_criteria: 2 to 5 short statements that anyone can check "
        "on the finished product. Only what the project description asks for; "
        "say what must work and not how to build it.\n\n"
        "Return ONLY a JSON array, with feature and card names copied verbatim:\n"
        '[{"feature": "...", "uses": ["<card name>"], '
        '"acceptance_criteria": ["..."]}]'
    )
    try:
        raw = str(
            await LLMAbstraction().analyze(
                prompt, _Ctx(), operation="fit_missing_features"
            )
        )
        answers = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
    except Exception as exc:
        logger.warning(f"[spec_coverage] _fit_missing failed: {exc}")
        return fits
    by_name = {task.name: task for task in builders}
    for answer in answers if isinstance(answers, list) else []:
        feature = answer.get("feature") if isinstance(answer, dict) else None
        if not isinstance(feature, str) or feature not in fits:
            continue
        fit = fits[feature]
        uses, criteria = answer.get("uses"), answer.get("acceptance_criteria")
        if isinstance(uses, list) and all(name in by_name for name in map(str, uses)):
            fit.uses = [by_name[str(name)] for name in uses]
        if isinstance(criteria, list) and any(str(c).strip() for c in criteria):
            fit.criteria = [str(c).strip() for c in criteria if str(c).strip()]
    return fits


def _delivers(task: Task) -> str:
    """Say in a line what a card delivers: its text opens with that."""
    return textwrap.shorten(task.description.split("\n")[0], 300, placeholder=" ...")


def _missing_description(feature: str, uses: List[Task]) -> str:
    """Return the text of a missing feature's card."""
    text = (
        f"This feature was missing from the plan: '{feature}'. "
        "Implement it as described in the project spec."
    )
    if uses:
        text += (
            " It uses what these cards deliver, and they are finished when you "
            "start. Import and call their code; do not write it again:\n"
            + "\n".join(f"- {task.name}: {_delivers(task)}" for task in uses)
        )
    return text


async def check_spec_coverage(
    description: str,
    tasks: List[Task],
) -> List[Task]:
    """
    Verify all spec features have tasks; return gap tasks for any missing.

    Called by :class:`SpecCoverageAugmenter` inside the decomposer
    chain (issue #456 Stage 4).  Synthesized gap tasks then flow
    through ``_infer_smart_dependencies`` and foundation wiring as
    first-class graph members.  Non-fatal: any internal error returns
    [] so the pipeline never stalls.

    Parameters
    ----------
    description : str
        Original project description / specification.
    tasks : List[Task]
        Current task list after decomposition.

    Returns
    -------
    List[Task]
        Gap Task objects to append to the task list, one per uncovered
        feature. Empty list when all features are covered or on any error.

    Notes
    -----
    Gap tasks carry the ``spec_gap`` label so Cato's display role
    classifier can distinguish them from normal decomposed tasks.
    """
    try:
        features = await extract_spec_features(description)
        if not features:
            logger.info(
                "[spec_coverage] No features extracted — skipping coverage check"
            )
            return []

        uncovered = await _llm_confirm_uncovered(features, tasks)
        if uncovered is None:
            # LLM coverage check unavailable — fall back to the keyword scan
            # so the pipeline stays non-fatal (less precise, but a missing
            # safety net is worse than a coarse one).
            logger.warning(
                "[spec_coverage] LLM coverage check unavailable; "
                "falling back to keyword scan"
            )
            uncovered = find_uncovered_features(features, tasks)

        if not uncovered:
            logger.info(
                f"[spec_coverage] All {len(features)} spec features have coverage"
            )
            return []

        logger.warning(
            f"[spec_coverage] {len(uncovered)} spec feature(s) have no task: "
            f"{uncovered}"
        )

        fits = await _fit_missing(description, uncovered, tasks)
        gap_tasks: List[Task] = []
        now = datetime.now(timezone.utc)
        for feature in uncovered:
            task_name = f"Implement {feature.title()}"
            gap_tasks.append(
                Task(
                    id=f"gap_{uuid.uuid4().hex[:12]}",
                    name=task_name,
                    description=_missing_description(feature, fits[feature].uses),
                    status=TaskStatus.TODO,
                    priority=Priority.HIGH,
                    labels=["spec_gap"],
                    dependencies=[used.id for used in fits[feature].uses],
                    uses=[used.id for used in fits[feature].uses],
                    acceptance_criteria=fits[feature].criteria,
                    estimated_hours=3.0,
                    assigned_to=None,
                    created_at=now,
                    updated_at=now,
                    due_date=None,
                )
            )
            logger.info(f"[spec_coverage] Synthesized gap task: '{task_name}'")

        return gap_tasks

    except Exception as exc:
        logger.warning(f"[spec_coverage] check_spec_coverage failed (non-fatal): {exc}")
        return []
