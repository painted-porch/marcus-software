"""A card as the planner holds it, before it is on any board."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

#: The type of a card whose maker names none (kernel contract 4.0.0).
DEFAULT_TASK_TYPE = "task"


class TaskStatus(Enum):
    """Where a card stands, in the board's words."""

    TODO = "todo"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    BLOCKED = "blocked"


class Priority(Enum):
    """How urgent a card is, in the board's words."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class Task:
    """
    One card.

    The fields a seed spec has carry what the board gets; the rest is for the
    planner's own use. ``id`` is the planner's: the board gives its own.
    """

    id: str
    name: str
    description: str
    status: TaskStatus
    priority: Priority
    assigned_to: Optional[str]
    created_at: datetime
    updated_at: datetime
    due_date: Optional[datetime]
    estimated_hours: float
    actual_hours: float = 0.0
    dependencies: List[str] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    source_type: Optional[str] = None
    source_context: Optional[Dict[str, Any]] = None
    completion_criteria: Optional[List[str]] = None
    acceptance_criteria: List[str] = field(default_factory=list)
    task_type: str = DEFAULT_TASK_TYPE
    inputs: Dict[str, Any] = field(default_factory=dict)
    #: The cards whose finished work this one calls, by id. They are among its
    #: ``dependencies`` too; a link that is only guessed gives way to them.
    uses: List[str] = field(default_factory=list)
