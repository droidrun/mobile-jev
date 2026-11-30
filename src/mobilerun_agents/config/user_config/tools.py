from typing import Annotated

from pydantic import Field, PositiveFloat, PositiveInt, field_validator

from .section import Section
from .types import ScrollDirection, SwipePath


class ToolsConfig(Section):
    exclude: list[str] | None = None
    max_schema_combinations: PositiveInt = 18
    wait_duration: PositiveFloat = 1
    swipe_duration: PositiveFloat = 0.5
    swipe_paths: Annotated[dict[ScrollDirection, SwipePath], Field(min_length=4)] = {
        "up": ((0.5, 0.2), (0.5, 0.8)),
        "down": ((0.5, 0.8), (0.5, 0.2)),
        "left": ((0.2, 0.5), (0.8, 0.5)),
        "right": ((0.8, 0.5), (0.2, 0.5)),
    }

    @field_validator("exclude")
    @classmethod
    def _public_tool_exclusions(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return ["type" if name == "input_text" else name for name in value]
