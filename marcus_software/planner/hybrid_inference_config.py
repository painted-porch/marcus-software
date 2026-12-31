"""How certain a guessed dependency has to be, and how much work it may take."""

from dataclasses import dataclass


@dataclass
class HybridInferenceConfig:
    """
    Settings of ``HybridDependencyInferer``.

    Attributes
    ----------
    pattern_confidence_threshold : float
        A pattern less certain than this, from 0 to 1, is not used.
    max_tasks_for_inference : int
        Above this many cards nothing is guessed: every pair is looked at.
    inference_time_budget_seconds : float
        After this long nothing is guessed either.
    """

    pattern_confidence_threshold: float = 0.8
    max_tasks_for_inference: int = 200
    inference_time_budget_seconds: float = 20.0

    def validate(self) -> None:
        """
        Refuse values that make no sense.

        Raises
        ------
        ValueError
            Naming the value.
        """
        if not 0.0 <= self.pattern_confidence_threshold <= 1.0:
            raise ValueError("pattern_confidence_threshold must be between 0.0 and 1.0")
        if self.max_tasks_for_inference < 1:
            raise ValueError("max_tasks_for_inference must be at least 1")
        if self.inference_time_budget_seconds <= 0:
            raise ValueError("inference_time_budget_seconds must be positive")
