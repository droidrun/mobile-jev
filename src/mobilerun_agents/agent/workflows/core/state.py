import json
from typing import Literal, cast

from mobilerun.models.context import JSONValue
from mobilerun.utils.redaction import Redactor
from mobilerun_core import Action
from pydantic import BaseModel, ConfigDict, Field

from mobilerun_agents.config.settings import DEFAULT_MAX_STEPS

from .privacy import mask_value
from .snapshot import StepSnapshot


class JevAbstention(BaseModel):
    choice: str
    confidence: float | None
    target_confidence: float | None
    cutoff: float
    thought: str | None
    choices: str


class TerminalStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    success: bool
    message: str | None = None
    reason: str
    jev_abstention: JevAbstention | None = None


class Outcome(BaseModel):
    """Internal result, carrying schema-checked JSON until the public result is built."""

    status: TerminalStatus
    output: JSONValue = None

    @classmethod
    def completed(
        cls,
        success: bool,
        message: str | None,
        raw_output: object,
        schema: type[BaseModel] | None,
    ) -> "Outcome":
        status = TerminalStatus(success=success, message=message, reason="complete")
        if not success or schema is None:
            return cls(status=status)
        # Keep the input shape so alias-only models can still validate after masking.
        schema.model_validate_json(json.dumps(raw_output), strict=True)
        return cls(status=status, output=cast(JSONValue, raw_output))

    def redacted(self, redactor: Redactor) -> "Outcome":
        return Outcome(
            status=self.status.model_copy(
                update={"message": mask_value(self.status.message, redactor)}
            ),
            output=mask_value(self.output, redactor),
        )


class ActionRecord(BaseModel):
    step: int
    action: Action
    call_id: str
    ok: bool
    summary: str
    thought: str | None = None
    before: StepSnapshot
    screen_changed: bool | None = None


class AgentState(BaseModel):
    goal: str = ""
    notes: list[str] = Field(default_factory=list)
    actions: list[ActionRecord] = Field(default_factory=list)
    current: StepSnapshot | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    repairs: int = 0
    repair: str | None = None
    retry_with_delegate: bool = False
    delegate_intent: str = ""
    outcome: TerminalStatus | None = None

    @property
    def step_count(self) -> int:
        return self.actions[-1].step if self.actions else 0


class FailureSummary(BaseModel):
    blockers: list[str]
    thoughts: list[str]
    screens: list[tuple[str, str, int]]
    actions: list[str]


class SubgoalResult(BaseModel):
    subgoal: str
    status: TerminalStatus
    summary: FailureSummary | None = None
    before_screen: tuple[str | None, str | None] | None = None
    after_screen: tuple[str | None, str | None] | None = None
    screen_changed: bool | None = None


class PlanningState(BaseModel):
    goal: str = ""
    executor: Literal["decision", "decision_delegate", "llm", "custom"] = "custom"
    plan: list[str] = Field(default_factory=list)
    results: list[SubgoalResult] = Field(default_factory=list)
    planner_turns: int = 0
    executor_steps: int = 0
    actions: list[ActionRecord] = Field(default_factory=list)
    current: StepSnapshot | None = None
    notes: list[str] = Field(default_factory=list)
    max_steps: int = DEFAULT_MAX_STEPS
