"""Selectors choose actions; the workflow alone executes them."""

from abc import ABC, abstractmethod
from typing import Literal

from llama_index.core.llms import ChatMessage
from llama_index.core.memory import Memory
from llama_index.core.tools import ToolSelection
from mobilerun.core.screen import ScreenSnapshot
from mobilerun_core import AsyncDevice
from pydantic import BaseModel, Field
from workflows import Context

from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
from mobilerun_agents.agent.workflows.core.state import AgentState, JevAbstention

NativeToolAPI = Literal["responses", "chat_completions", "anthropic", "gemini"]


class Selection(BaseModel):
    calls: list[ToolSelection] = Field(default_factory=list)
    thought: str | None = None
    confidence: float | None = None
    abstained: bool = False
    jev_abstention: JevAbstention | None = None
    chat_turn: tuple[ChatMessage, ChatMessage] | None = Field(
        default=None, exclude=True, repr=False
    )


class ActionSelector(ABC):
    memory_token_limit: int | None = None

    @abstractmethod
    async def select(
        self, ctx: Context[AgentState], device: AsyncDevice, memory: Memory, registry: ToolRegistry
    ) -> Selection: ...

    @staticmethod
    async def _selection_screen(
        ctx: Context[AgentState], snapshot: StepSnapshot, registry: ToolRegistry, *, vision: bool
    ) -> tuple[StepSnapshot, ScreenSnapshot | None]:
        screen = registry.screen
        if screen is None:
            return snapshot, None
        if not vision:
            return snapshot, screen.current(snapshot)
        projected, live = await screen.with_image(snapshot)
        if projected is not snapshot:
            async with ctx.store.edit_state() as state:
                state.current = projected
        return projected, live

    @staticmethod
    def _previous_action_feedback(state: AgentState) -> str | None:
        changed = state.actions[-1].screen_changed if state.actions else None
        return {
            True: "Previous action changed the screen",
            False: "Previous action did not change the screen",
            None: None,
        }[changed]
