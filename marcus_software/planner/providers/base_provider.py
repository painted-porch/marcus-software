"""What every language model the planner can ask has in common."""

from abc import ABC, abstractmethod
from typing import Any


class BaseLLMProvider(ABC):
    """One way to reach a language model."""

    @abstractmethod
    async def complete(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        """
        Ask the model, and return its answer.

        Parameters
        ----------
        prompt : str
            The question.
        *args, **kwargs : Any
            What the provider takes besides, such as the longest answer allowed.

        Returns
        -------
        str
            The text of the answer.
        """
