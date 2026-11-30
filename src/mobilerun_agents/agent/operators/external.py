"""Run an operator registered by an installed package."""

from collections.abc import Sequence
from functools import cached_property
from typing import TypeVar

from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator, load_operator
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ExternalOperator(Operator):
    """Borrow extensions and delegate to one lazily loaded operator instance."""

    def __init__(self, plugin: str, *, extensions: Sequence[Extension] = ()) -> None:
        super().__init__(extensions=extensions)
        self._plugin = plugin

    @cached_property
    def _operator(self) -> Operator:
        return load_operator(self._plugin)(extensions=self.extensions)

    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        # The plug-in's public entry point validates the pairing before dispatch.
        return await self._operator.do(
            device, instruction, output=output, max_steps=max_steps, timeout=timeout
        )
