from typing import Any

from llama_index.core.memory import InsertMethod
from llama_index.core.memory.memory import DEFAULT_TOKEN_LIMIT
from pydantic import Field, PositiveInt, ValidationInfo, field_validator

from .section import Section

_MEMORY_BLOCKS = {
    "executor": ("setup", "goal", "last_step", "history", "app_cards"),
    "planner": ("setup", "goal", "last_subgoal", "subgoal_history"),
}


class AgentMemoryConfig(Section):
    blocks: list[str] = Field(default_factory=list)
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MemoryConfig(Section):
    token_limit: PositiveInt = DEFAULT_TOKEN_LIMIT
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
