"""Unit tests for what the planner says about how well its cards cover the ask."""

from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from marcus_software.planner import nlp_tools

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("score", "after", "told"),
    [
        (0.5, {"play": ["gap"], "score": ["t"]}, (0.5, 0.5, 1.0)),
        (0.5, None, (0.5, 0.5, 0.5)),
        (None, None, (None, None, None)),
    ],
)
async def test_coverage_is_told_as_a_share(
    score: Optional[float], after: Optional[Dict[str, List[str]]], told: Any
) -> None:
    """The share of outcomes with a card, before and after gaps were filled.

    Where no gap was filled the two are one, and where nothing was measured
    nothing is told.
    """
    with patch.object(nlp_tools, "AdvancedPRDParser"):
        planner = nlp_tools.NaturalLanguageProjectCreator()
    for name in (
        "intent_fidelity_score",
        "coverage_before_fill",
        "coverage_after_fill",
    ):
        setattr(planner, f"_project_{name}", None)

    await planner._emit_intent_fidelity_event(
        project_name="snake",
        decomposer="feature_based",
        intent_fidelity_score=score,
        coverage_before_fill={"play": [], "score": ["t"]},
        coverage_after_fill=after,
        gap_filled_outcomes=[],
    )

    assert (
        planner._project_intent_fidelity_score,
        planner._project_coverage_before_fill,
        planner._project_coverage_after_fill,
    ) == told
