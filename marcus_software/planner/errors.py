"""What the planner raises when there is no plan."""

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class ErrorContext:
    """What was being done when it went wrong."""

    operation: str = ""
    integration_name: Optional[str] = None
    custom_context: Optional[Dict[str, Any]] = None


class PlanningError(RuntimeError):
    """
    There is no plan.

    Parameters
    ----------
    message : str
        What went wrong, for whoever asked for the plan.
    context : Optional[ErrorContext]
        What was being done.
    """

    def __init__(self, message: str, context: Optional[ErrorContext] = None) -> None:
        super().__init__(message)
        self.context = context or ErrorContext()


class BusinessLogicError(PlanningError):
    """The description, or what the model made of it, gives no project."""


class AIProviderError(PlanningError):
    """
    The language model could not be asked, or its answer could not be used.

    Parameters
    ----------
    provider_name : str
        Who was asked.
    operation : str
        What for.
    context : Optional[ErrorContext]
        What was being done. Its ``details``, or else its ``original_error``,
        become part of the message.
    """

    def __init__(
        self,
        provider_name: str = "unknown",
        operation: str = "unknown",
        context: Optional[ErrorContext] = None,
    ) -> None:
        told = (context.custom_context if context else None) or {}
        why = told.get("details") or told.get("original_error")
        message = f"AI provider error: {operation} failed for {provider_name}"
        super().__init__(f"{message}. {why}" if why else message, context)
        self.service_name = provider_name
        self.operation = operation
