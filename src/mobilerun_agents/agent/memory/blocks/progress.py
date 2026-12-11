from pydantic import Field

from mobilerun_agents.agent.workflows.core.state import AgentState
from mobilerun_agents.config.user_config import AgentConfig

from ..utils.rendering.progress import render_progress
from . import StateBlock


class ProgressBlock(StateBlock[AgentState, str]):
    """Keep live progress warnings visible without adding older action history."""

    name: str = "progress"
    priority: int = 0
    config: AgentConfig = Field(default_factory=AgentConfig)

    async def render(self, state: AgentState) -> str:
        return render_progress(state, self.config)
