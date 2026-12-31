"""
Which planned cards wait for which others, by what they are called.

Every pair of cards is held against a list of patterns ("a test waits for what
it tests"). It was called hybrid when a language model was asked about the
pairs no pattern fits. Its answers never came to be used
(painted-porch/marcus#1198), and only the patterns are left.
"""

import asyncio
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from marcus_software.planner.dependency_inferer import (
    DependencyGraph,
    DependencyInferer,
    InferredDependency,
)
from marcus_software.planner.enhanced_task_classifier import EnhancedTaskClassifier
from marcus_software.planner.hybrid_inference_config import HybridInferenceConfig
from marcus_software.planner.models import Task

logger = logging.getLogger(__name__)


class HybridDependencyInferer(DependencyInferer):
    """
    Finds dependencies between planned cards.

    Parameters
    ----------
    config : Optional[HybridInferenceConfig]
        How certain a pattern has to be, and how much work it may take.
    """

    def __init__(self, config: Optional[HybridInferenceConfig] = None) -> None:
        super().__init__()
        self.config = config or HybridInferenceConfig()
        self.config.validate()
        self.task_classifier = EnhancedTaskClassifier()

    async def infer_dependencies(self, tasks: List[Task]) -> DependencyGraph:
        """
        Find the dependencies between the cards.

        Parameters
        ----------
        tasks : List[Task]
            The planned cards.

        Returns
        -------
        DependencyGraph
            The dependencies found, none of them in a circle. There are none
            when there are too many cards or it takes too long: every pair is
            looked at, and 834 cards once stopped a server for minutes. What
            the cards declare themselves is not in it.
        """
        if len(tasks) > self.config.max_tasks_for_inference:
            logger.warning(
                f"Dependency inference skipped: {len(tasks)} tasks exceed the "
                f"cap of {self.config.max_tasks_for_inference}; using explicit "
                "dependencies only."
            )
            return self._build_dependency_graph(tasks, [])
        try:
            found = await asyncio.wait_for(
                asyncio.to_thread(self._pattern_dependencies_sync, tasks),
                timeout=self.config.inference_time_budget_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Dependency inference abandoned after the "
                f"{self.config.inference_time_budget_seconds:g}s budget over "
                f"{len(tasks)} tasks; using explicit dependencies only."
            )
            return self._build_dependency_graph(tasks, [])
        certain = [
            dep
            for dep in found.values()
            if dep.confidence >= self.config.pattern_confidence_threshold
        ]
        kept = self._clean_dependencies(certain)
        logger.info(
            f"{len(found)} dependencies fit a pattern; {len(certain)} are certain "
            f"enough, and {len(kept)} say something new"
        )
        return self._build_dependency_graph(tasks, kept)

    def _pattern_dependencies_sync(
        self, tasks: List[Task]
    ) -> Dict[Tuple[str, str], InferredDependency]:
        """Return the best fitting pattern of each pair. Slow; runs in a thread."""
        best: Dict[Tuple[str, str], InferredDependency] = {}
        for waiting in tasks:
            for first in tasks:
                if waiting.id == first.id:
                    continue
                for pattern in self.dependency_patterns:
                    dep = self._check_pattern(waiting, first, pattern)
                    if dep is None:
                        continue
                    pair = (dep.dependent_task_id, dep.dependency_task_id)
                    if pair not in best or best[pair].confidence < dep.confidence:
                        best[pair] = dep
        return best

    def _build_dependency_graph(
        self, tasks: List[Task], dependencies: List[InferredDependency]
    ) -> DependencyGraph:
        """Build the graph, and break a circle where its weakest link is."""
        waiting_for: Dict[str, List[str]] = defaultdict(list)
        waits_for: Dict[str, List[str]] = defaultdict(list)
        for dep in dependencies:
            waiting_for[dep.dependency_task_id].append(dep.dependent_task_id)
            waits_for[dep.dependent_task_id].append(dep.dependency_task_id)
        graph = DependencyGraph(
            nodes={task.id: task for task in tasks},
            edges=dependencies,
            adjacency_list=dict(waiting_for),
            reverse_adjacency=dict(waits_for),
        )
        return self._resolve_cycles(graph) if graph.has_cycle() else graph
