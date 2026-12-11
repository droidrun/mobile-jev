"""State and prompt inputs available to a selector or planner."""

from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, Literal, Protocol, TypeVar

from ..events import Detail

StateT = TypeVar("StateT", covariant=True)
StateIn = TypeVar("StateIn", contravariant=True)


class TurnStore(Protocol[StateT]):
    async def get_state(self) -> StateT: ...

    def edit_state(self) -> AbstractAsyncContextManager[StateT]: ...


class TurnContext(Protocol[StateT]):
    @property
    def store(self) -> TurnStore[StateT]: ...

    def write_event_to_stream(self, ev: Detail) -> None: ...


@dataclass(frozen=True)
class PromptImage:
    data: bytes | None = field(default=None, repr=False)
    path: Path | None = field(default=None, repr=False)
    url: str | None = field(default=None, repr=False)
    mime_type: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class PromptAttachment:
    """An optional formatted block supplied by a memory plugin."""

    format: str
    payload: Mapping[str, object] = field(repr=False)


@dataclass(frozen=True)
class PromptMessage:
    role: str
    blocks: tuple[str | PromptImage | PromptAttachment, ...] = field(repr=False)

    @property
    def content(self) -> str:
        return "\n".join(block for block in self.blocks if isinstance(block, str))


class PromptMemory(Protocol, Generic[StateIn]):
    async def read(
        self,
        ctx: TurnContext[StateIn],
        *,
        vision: bool = True,
        selector: Literal["jev", "llm"] | None = None,
    ) -> list[PromptMessage]: ...
