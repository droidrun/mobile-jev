from typing import Any

from llama_index.core.memory import InsertMethod
from pydantic import Field, PositiveInt, ValidationInfo, field_validator

from .section import Section

DEFAULT_TOKEN_LIMIT = 50_000

_MEMORY_BLOCKS = {
    "executor": ("setup", "goal", "last_step", "progress", "app_cards"),
    "planner": ("setup", "goal", "last_subgoal", "subgoal_history"),
}


class AgentMemoryConfig(Section):
    blocks: list[str] = Field(default_factory=list)
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MemoryConfig(Section):
    token_limit: PositiveInt = DEFAULT_TOKEN_LIMIT
    chat_history_ratio: float = Field(default=0.7, gt=0, lt=1)
    insert_method: InsertMethod = InsertMethod.USER
    executor: AgentMemoryConfig = Field(
        default_factory=lambda: AgentMemoryConfig(blocks=list(_MEMORY_BLOCKS["executor"]))
    )
    planner: AgentMemoryConfig = Field(
        default_factory=lambda: AgentMemoryConfig(blocks=list(_MEMORY_BLOCKS["planner"]))
    )

    @field_validator("executor", "planner", mode="before")
    @classmethod
    def _default_blocks(cls, value: object, info: ValidationInfo) -> object:
        match value:
            case dict() if "blocks" not in value:
                return {"blocks": list(_MEMORY_BLOCKS[info.field_name or ""]), **value}
            case _:
                return value
