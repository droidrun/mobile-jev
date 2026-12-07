"""Own the private, budgeted memory for one workflow invocation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from llama_index.core.memory import BaseMemoryBlock, Memory
from pydantic import PrivateAttr
from sqlalchemy.ext.asyncio import AsyncEngine

from mobilerun_agents.agent.workflows.core.state import PlanningState
from mobilerun_agents.config.user_config import MemoryConfig, MobileConfig

from .models import NO_MEMORY_BLOCKS, BlockContext, BlockFactory
from .registry import configured_blocks
from .utils.rendering.template import BlockPrompt
from .utils.storage import engine as storage


class RunMemory(Memory):
    _owned_engine: AsyncEngine | None = PrivateAttr(default=None)

    async def aclose(self) -> None:
        """Release the private SQLite connection after the workflow stops using memory."""
        if self._owned_engine is not None:
            await self._owned_engine.dispose()

    @classmethod
    def for_executor(
        cls,
        config: MobileConfig,
        platform: str,
        async_engine: AsyncEngine | None = None,
        session_id: str | None = None,
        extra: Mapping[str, BlockFactory] = NO_MEMORY_BLOCKS,
    ) -> RunMemory:
        blocks = configured_blocks(BlockContext("executor", platform, {}, config), extra)
        return cls._from_blocks(config.memory, blocks, async_engine, session_id)

    @classmethod
    def for_planner(
        cls,
        config: MobileConfig,
        state: PlanningState,
        platform: str,
        extra: Mapping[str, BlockFactory] = NO_MEMORY_BLOCKS,
    ) -> RunMemory:
        blocks = configured_blocks(BlockContext("planner", platform, {}, config, state), extra)
        return cls._from_blocks(config.memory, blocks)

    @classmethod
    def prepare_children(
        cls,
        config: MobileConfig,
        platform: str,
        extra: Mapping[str, BlockFactory] = NO_MEMORY_BLOCKS,
    ) -> Callable[[], RunMemory]:
        """Build the first child's blocks up front, without opening a memory engine."""
        first: list[BaseMemoryBlock[Any]] | None = configured_blocks(
            BlockContext("executor", platform, {}, config), extra
        )

        def new_memory() -> RunMemory:
            nonlocal first
            if first is None:
                return cls.for_executor(config, platform, extra=extra)
            blocks, first = first, None
            return cls._from_blocks(config.memory, blocks)

        return new_memory

    @classmethod
    def _from_blocks(
        cls,
        config: MemoryConfig,
        blocks: list[BaseMemoryBlock[Any]],
        async_engine: AsyncEngine | None = None,
        session_id: str | None = None,
    ) -> RunMemory:
        owned_engine = storage.private_engine() if async_engine is None else None
        memory = cast(
            RunMemory,
            cls.from_defaults(
                session_id=session_id,
                token_limit=config.token_limit,
                chat_history_token_ratio=config.chat_history_ratio,
                insert_method=config.insert_method,
                memory_blocks=blocks,
                memory_blocks_template=BlockPrompt(),
                async_engine=async_engine if async_engine is not None else owned_engine,
            ),
        )
        memory._owned_engine = owned_engine
        return memory
