"""Natural Language Task Processing Utilities.

Shared utilities for natural language task creation tools.
Eliminates code duplication between create_project and add_feature.
"""

import logging
from enum import Enum
from typing import FrozenSet, List

from marcus_software.planner.models import Task

logger = logging.getLogger(__name__)


class TaskType(Enum):
    """Task type classification."""

    DESIGN = "design"
    DEPLOYMENT = "deployment"
    IMPLEMENTATION = "implementation"
    TESTING = "testing"
    INTEGRATION = "integration"
    DOCUMENTATION = "documentation"
    INFRASTRUCTURE = "infrastructure"
    OTHER = "other"


class SafetyChecker:
    """Apply safety checks to ensure logical task ordering."""

    def __init__(self) -> None:
        """Initialize SafetyChecker with enhanced task classifier."""
        from marcus_software.planner.enhanced_task_classifier import (
            EnhancedTaskClassifier,
        )

        self.task_classifier = EnhancedTaskClassifier()

    def apply_deployment_dependencies(self, tasks: List[Task]) -> List[Task]:
        """
        Ensure deployment tasks depend on implementation and testing tasks.

        This prevents premature deployment by establishing proper dependencies.

        Parameters
        ----------
        tasks : List[Task]
            List of tasks to check

        Returns
        -------
        List[Task]
            List of tasks with updated dependencies
        """
        deployment_tasks = self.task_classifier.filter_by_type(
            tasks, TaskType.DEPLOYMENT
        )
        implementation_tasks = self.task_classifier.filter_by_type(
            tasks, TaskType.IMPLEMENTATION
        )
        testing_tasks = self.task_classifier.filter_by_type(tasks, TaskType.TESTING)

        for deploy_task in deployment_tasks:
            # Ensure deployment depends on ALL implementation tasks
            for impl_task in implementation_tasks:
                if impl_task.id not in deploy_task.dependencies:
                    deploy_task.dependencies.append(impl_task.id)
                    logger.debug(
                        f"Added dependency: {deploy_task.name} depends on "
                        f"{impl_task.name}"
                    )

            # Ensure deployment depends on ALL testing tasks
            for test_task in testing_tasks:
                if test_task.id not in deploy_task.dependencies:
                    deploy_task.dependencies.append(test_task.id)
                    logger.debug(
                        f"Added dependency: {deploy_task.name} depends on "
                        f"{test_task.name}"
                    )

        return tasks

    def apply_testing_dependencies(self, tasks: List[Task]) -> List[Task]:
        """
        Ensure testing tasks depend on implementation tasks.

        Parameters
        ----------
        tasks : List[Task]
            List of tasks to check

        Returns
        -------
        List[Task]
            List of tasks with updated dependencies
        """
        testing_tasks = self.task_classifier.filter_by_type(tasks, TaskType.TESTING)
        implementation_tasks = self.task_classifier.filter_by_type(
            tasks, TaskType.IMPLEMENTATION
        )

        for test_task in testing_tasks:
            # Find related implementation tasks (by matching labels or keywords)
            related_impl_tasks = SafetyChecker._find_related_tasks(
                test_task, implementation_tasks
            )

            if not related_impl_tasks:
                logger.warning(
                    f"No related implementation tasks found for test task "
                    f"'{test_task.name}' with labels: {test_task.labels}"
                )
            else:
                logger.info(
                    f"Found {len(related_impl_tasks)} related implementation "
                    f"tasks for '{test_task.name}'"
                )

            for impl_task in related_impl_tasks:
                if impl_task.id not in test_task.dependencies:
                    test_task.dependencies.append(impl_task.id)
                    logger.info(
                        f"Added dependency: {test_task.name} depends on "
                        f"{impl_task.name}"
                    )

        return tasks

    def apply_implementation_dependencies(self, tasks: List[Task]) -> List[Task]:
        """
        Ensure implementation tasks depend on design tasks.

        Supports both bundled domain designs (GH-108) and per-feature designs
        for backward compatibility with existing workflows.

        Bundled designs have IDs like: design_user_authentication
        Per-feature designs have IDs like: task_user-login_design

        Parameters
        ----------
        tasks : List[Task]
            List of tasks to check

        Returns
        -------
        List[Task]
            List of tasks with updated dependencies
        """
        design_tasks = self.task_classifier.filter_by_type(tasks, TaskType.DESIGN)
        implementation_tasks = self.task_classifier.filter_by_type(
            tasks, TaskType.IMPLEMENTATION
        )

        # Separate bundled and per-feature designs (GH-108)
        bundled_design_tasks = [
            dt for dt in design_tasks if dt.id.startswith("design_")
        ]
        per_feature_design_tasks = [
            dt for dt in design_tasks if not dt.id.startswith("design_")
        ]

        logger.info(
            f"Found {len(bundled_design_tasks)} bundled domain designs, "
            f"{len(per_feature_design_tasks)} per-feature designs"
        )

        for impl_task in implementation_tasks:
            # Try bundled designs first (domain-level, GH-108)
            related_design_tasks = SafetyChecker._find_related_tasks(
                impl_task, bundled_design_tasks
            )

            # Fallback to per-feature designs for backward compatibility
            if not related_design_tasks:
                related_design_tasks = SafetyChecker._find_related_tasks(
                    impl_task, per_feature_design_tasks
                )
                if related_design_tasks:
                    logger.debug(
                        f"Using per-feature design dependencies for "
                        f"'{impl_task.name}' (bundled designs not found)"
                    )

            if not related_design_tasks:
                logger.debug(f"No design dependencies found for '{impl_task.name}'")
            else:
                logger.info(
                    f"Found {len(related_design_tasks)} design tasks "
                    f"for '{impl_task.name}'"
                )

            for design_task in related_design_tasks:
                if design_task.id not in impl_task.dependencies:
                    impl_task.dependencies.append(design_task.id)
                    logger.info(
                        f"Added design dependency: {impl_task.name} "
                        f"depends on {design_task.name}"
                    )

        return tasks

    @staticmethod
    def _find_related_tasks(task: Task, candidate_tasks: List[Task]) -> List[Task]:
        """Find tasks that are related based on labels and keywords."""
        related = []

        # Extract feature labels from task
        task_feature_labels = {
            label for label in task.labels if label.startswith("feature:")
        }

        for candidate in candidate_tasks:
            # First priority: Check feature label overlap (tasks in same feature)
            candidate_feature_labels = {
                label for label in candidate.labels if label.startswith("feature:")
            }
            if task_feature_labels & candidate_feature_labels:
                related.append(candidate)
                continue

            # Second priority: Check component label overlap
            task_component_labels = {
                label for label in task.labels if label.startswith("component:")
            }
            candidate_component_labels = {
                label for label in candidate.labels if label.startswith("component:")
            }
            if task_component_labels & candidate_component_labels:
                related.append(candidate)
                continue

            # Third priority: Check any label overlap (excluding type labels)
            task_other_labels = set(task.labels) - {
                label for label in task.labels if label.startswith("type:")
            }
            candidate_other_labels = set(candidate.labels) - {
                label for label in candidate.labels if label.startswith("type:")
            }
            if task_other_labels & candidate_other_labels:
                related.append(candidate)
                continue

            # Fourth priority: Check keyword similarity in names
            task_words = set(task.name.lower().split())
            candidate_words = set(candidate.name.lower().split())
            # Remove common words
            common_words = {
                "the",
                "a",
                "an",
                "and",
                "or",
                "for",
                "to",
                "in",
                "of",
                "design",
                "implement",
                "test",
                "create",
                "build",
                "develop",
            }
            task_words -= common_words
            candidate_words -= common_words

            # Need at least 2 matching words for keyword-based relation
            if len(task_words & candidate_words) >= 2:
                related.append(candidate)

        return related

    @staticmethod
    def validate_dependencies(
        tasks: List[Task], on_the_board: FrozenSet[str] = frozenset()
    ) -> List[str]:
        """
        Validate that all dependencies reference existing tasks.

        Parameters
        ----------
        tasks : List[Task]
            List of tasks to validate
        on_the_board : FrozenSet[str]
            Ids of cards that are there already.

        Returns
        -------
        List[str]
            List of validation errors (empty if valid)
        """
        errors = []
        task_ids = {task.id for task in tasks}

        for task in tasks:
            for dep_id in task.dependencies:
                if dep_id not in task_ids and dep_id not in on_the_board:
                    errors.append(
                        f"Task '{task.name}' has invalid dependency '{dep_id}'"
                    )

        return errors
