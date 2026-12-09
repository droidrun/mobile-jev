"""Selections and replayable, text-only chat turns."""

from dataclasses import dataclass, field

from mobilerun.models.context import JSONValue
from pydantic import BaseModel, Field

from ..workflows.core.state import JevAbstention


class SelectedCall(BaseModel):
    tool_id: str
    tool_name: str
    tool_kwargs: dict[str, JSONValue] = Field(repr=False)


@dataclass(frozen=True)
class ChatTurn:
    user: str = field(repr=False)
    assistant: str = field(repr=False)


class Selection(BaseModel):
    calls: list[SelectedCall] = Field(default_factory=list)
    thought: str | None = None
    confidence: float | None = None
    abstained: bool = False
    jev_abstention: JevAbstention | None = None
    chat_turn: ChatTurn | None = Field(default=None, exclude=True, repr=False)
