from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from llama_index.core.memory import BaseMemoryBlock

from mobilerun_agents.agent.workflows.core.state import PlanningState
from mobilerun_agents.config.user_config import AgentMemoryConfig, MobileConfig

AgentRole = Literal["executor", "planner"]


@dataclass(frozen=True)
class BlockContext:
    """Build-time inputs. Treat config and the optional planner setup state as read-only."""

    agent: AgentRole
    platform: str
    options: Mapping[str, object]
    config: MobileConfig
    state: PlanningState | None = None

    @property
    def role_config(self) -> AgentMemoryConfig:
        return (
            self.config.memory.executor if self.agent == "executor" else self.config.memory.planner
        )


BlockFactory = Callable[[BlockContext], BaseMemoryBlock[Any]]
NO_MEMORY_BLOCKS: Mapping[str, BlockFactory] = MappingProxyType({})
