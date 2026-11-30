"""Expose private verification feedback to one selection, not workflow state."""

from typing import Any

from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.memory import Memory
from pydantic import PrivateAttr


class VerificationPrompt(Memory):
    """One selector turn of private tool feedback; never write it to memory blocks."""

    _source: Memory = PrivateAttr()
    _feedback: list[str] = PrivateAttr()

    @classmethod
    def for_selection(cls, memory: Memory, feedback: list[str]) -> "VerificationPrompt":
        view = cls.model_construct(**vars(memory))
        view._source, view._feedback = memory, feedback
        return view

    async def aget(
        self, input: str | ChatMessage | None = None, **block_kwargs: Any
    ) -> list[ChatMessage]:
        messages = await self._source.aget(input, **block_kwargs)
        return [*messages, ChatMessage(role="user", content="\n".join(self._feedback))]
