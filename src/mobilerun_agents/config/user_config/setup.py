from typing import Self

from pydantic import model_validator

from .section import Section


class SetupConfig(Section):
    selector: str | None = None
    planner: str | None = None
    executor: str | None = None
    delegate: str | None = None

    @model_validator(mode="after")
    def _roles(self) -> Self:
        if self.selector and self.planner is None and self.executor is None:
            return self
        if self.selector is None and self.planner and self.executor:
            return self
        raise ValueError("Choose either a selector or both a planner and an executor")

    @property
    def action_profile(self) -> str:
        return self.selector or self.executor or ""
