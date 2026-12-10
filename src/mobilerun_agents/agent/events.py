"""Live workflow events, including safe tool selections and device-step links."""

from pydantic import Field
from workflows.events import Event

from .models.selection import SelectedCall
from .workflows.core.state import ActionRecord, SubgoalResult


class Observed(Event):
    step: int
    package: str | None = None
    activity: str | None = None
    planner: bool = False


class Selected(Event):
    step: int
    calls: list[SelectedCall]
    thought: str | None = None
    confidence: float | None = None
    abstained: bool = False


class Acted(Event):
    action: ActionRecord
    step_ids: list[int] = Field(default_factory=list)


class Repaired(Event):
    step: int
    attempt: int
    reason: str


class Subgoal(Event):
    text: str
    result: SubgoalResult | None = None
    step: int | None = None
    budget: int | None = None


class Detail(Event):
    section: str
    text: str


class Finished(Event):
    steps: int
    planner_turns: int | None = None
    budget: int | None = None
