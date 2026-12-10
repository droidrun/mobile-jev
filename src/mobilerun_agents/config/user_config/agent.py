from typing import Annotated

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from ..settings import DEFAULT_FAST_SYSTEM_PROMPT, DEFAULT_MAX_STEPS
from .section import Section


class DecisionConfig(Section):
    max_response_repair_attempts: PositiveInt = 3
    system_prompt: str = "assets/prompts/decision/system.jinja2"
    timeout: PositiveFloat = 120
    min_confidence: Annotated[float, Field(ge=0, le=1)] = 0
    max_options: Annotated[int, Field(gt=0, le=252)] = 252
    max_choices: Annotated[int, Field(gt=0, le=255)] = 255
    option_ranks: dict[str, int] = {"tap_element": 1, "tap": 1, "start_app": 2}
    image_min_side: PositiveInt = 280
    image_max_side: Annotated[int, Field(gt=0, le=1568)] = 1568
    jpeg_quality: Annotated[int, Field(ge=1, le=100)] = 85
    candidate_prompt: str = "assets/prompts/decision/candidate.jinja2"
    criteria_prompt: str = "assets/prompts/decision/criteria.jinja2"
    locate_prompt: str = "assets/prompts/decision/locate.jinja2"
    completion_prompt: str = "assets/prompts/decision/completion.jinja2"
    borrowed_text_limit: PositiveInt = 3
    edge_share: Annotated[float, Field(gt=0, lt=0.5)] = 0.1
    max_owner_screen_share: Annotated[float, Field(gt=0, le=1)] = 0.5
    knob_slack: Annotated[int, Field(ge=0)] = 4
    llm_request_prompt: str = "assets/prompts/llm/selection_request.jinja2"
    invalid_arguments_prompt: str = "assets/prompts/llm/invalid_arguments.jinja2"


class PlanningConfig(Section):
    subgoal_steps: PositiveInt = 10


class AgentConfig(Section):
    mask_screens: bool = False
    repeat_warn_after: PositiveInt = 3
    stuck_fail_after: PositiveInt = 5
    no_progress_note_after: PositiveInt = 3
    no_progress_fail_after: PositiveInt = 5
    cycle_note_after: PositiveInt = 3
    cycle_fail_after: PositiveInt = 4
    max_steps: PositiveInt = DEFAULT_MAX_STEPS
    planning_max_steps: PositiveInt = 40
    planning: PlanningConfig = Field(default_factory=PlanningConfig)
    workflow_timeout: PositiveFloat | None = None
    settle_delay: NonNegativeFloat = 0.1
    max_output_validation_attempts: PositiveInt = 2

    system_prompt: str = DEFAULT_FAST_SYSTEM_PROMPT
    parallel_tools: bool = True
    streaming: bool = True
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
