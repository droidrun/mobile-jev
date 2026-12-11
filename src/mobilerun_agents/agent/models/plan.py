"""Decisions a planner can return to the workflow."""

from dataclasses import dataclass

from mobilerun.models.context import JSONValue


@dataclass(frozen=True)
class Plan:
    subgoals: tuple[str, ...]
    findings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Finish:
    success: bool
    message: str
    output: dict[str, JSONValue] | None = None
