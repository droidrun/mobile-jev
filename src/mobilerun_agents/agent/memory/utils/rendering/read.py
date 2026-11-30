from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.memory import Memory
from workflows import Context

from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState


async def read_memory(
    memory: Memory, ctx: Context[AgentState] | Context[PlanningState]
) -> list[ChatMessage]:
    """Render memory from the latest persisted workflow state."""
    state = await ctx.store.get_state()
    return await memory.aget(state=state)
