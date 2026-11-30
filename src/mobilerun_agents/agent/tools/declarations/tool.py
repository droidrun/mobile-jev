from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, get_origin, get_type_hints

from mobilerun_core import AsyncDevice
from pydantic import BaseModel
from workflows import Context

from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState

from ..utils.schema.arguments import argument_model

RunContext = Context[AgentState] | Context[PlanningState]


@dataclass(frozen=True)
class Tool:
    function: Callable[..., Awaitable[Any]]
    arguments: type[BaseModel]
    injected: dict[str, str]
    sensitive_parameters: frozenset[str]

    async def invoke(self, ctx: RunContext, device: AsyncDevice, arguments: BaseModel) -> object:
        resources = {"context": ctx, "device": device}
        return await self.function(
            **dict(arguments), **{name: resources[kind] for name, kind in self.injected.items()}
        )

    @classmethod
    def from_callable(
        cls, function: Callable[..., Awaitable[Any]], sensitive_parameters: frozenset[str]
    ) -> Tool:
        if not inspect.iscoroutinefunction(function) or not inspect.getdoc(function):
            raise TypeError("Tools must be async functions with a docstring")
        hints = get_type_hints(function, include_extras=True)
        injected: dict[str, str] = {}
        fields: dict[str, Any] = {}
        for p in inspect.signature(function).parameters.values():
            if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                raise TypeError("Tool parameters must accept named arguments")
            annotation = hints[p.name]
            if annotation is Context or get_origin(annotation) is Context:
                injected[p.name] = "context"
            elif annotation is AsyncDevice:
                injected[p.name] = "device"
            else:
                if p.name in sensitive_parameters and p.default is not p.empty:
                    raise TypeError("Sensitive tool parameters cannot declare a default")
                fields[p.name] = (annotation, ... if p.default is p.empty else p.default)
        if not sensitive_parameters <= fields.keys():
            raise TypeError("Only public tool parameters can be marked sensitive")
        return cls(
            function, argument_model(function.__name__, fields), injected, sensitive_parameters
        )
