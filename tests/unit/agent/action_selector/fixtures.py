"""One selector turn over an explicit tool registry and projected screen."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from mobilerun_core import AsyncDevice

from mobilerun_agents.agent.action_selector.llm.memory import LlamaIndexPromptMemory

if TYPE_CHECKING:
    from mobilerun_agents.agent.action_selector.base import ActionSelector
    from mobilerun_agents.agent.models.selection import Selection
    from mobilerun_agents.agent.tools.registry import ToolRegistry
    from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
    from mobilerun_agents.agent.workflows.core.state import AgentState


class Store:
    def __init__(self, get_state: Callable[[], Awaitable[AgentState]]) -> None:
        self.get_state = get_state

    @asynccontextmanager
    async def edit_state(self) -> AsyncIterator[AgentState]:
        yield await self.get_state()


class Turn:
    def __init__(
        self,
        goal: str = "Test",
        *,
        device: AsyncDevice,
        registry: ToolRegistry,
        snapshot: StepSnapshot | None = None,
    ) -> None:
        from mobilerun_agents.agent.workflows.core.state import AgentState

        self.device = device
        self.registry = registry
        self.state = AgentState(goal=goal)
        if snapshot is not None:
            self.observe(snapshot)
        self.events: list[object] = []
        self.ctx: Any = SimpleNamespace(
            store=Store(self.get_state),
            write_event_to_stream=self.events.append,
        )
        self.memory: Any = SimpleNamespace(aget=AsyncMock(return_value=[]))

    def observe(self, snapshot: StepSnapshot) -> None:
        self.state.current = snapshot
        self.state.repairs = 0
        self.state.retry_with_delegate = False

    async def get_state(self) -> AgentState:
        return self.state

    async def select(self, selector: ActionSelector) -> Selection:
        prompt = LlamaIndexPromptMemory(self.memory)
        return await selector.select(self.ctx, self.device, prompt, self.registry)
