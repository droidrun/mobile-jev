from collections.abc import Awaitable, Callable
from typing import Any, overload

from .tool import Tool


@overload
def tool(fn: Callable[..., Awaitable[Any]]) -> Tool: ...


@overload
def tool(fn: None = None) -> Callable[[Callable[..., Awaitable[Any]]], Tool]: ...


def tool(
    fn: Callable[..., Awaitable[Any]] | None = None,
) -> Tool | Callable[[Callable[..., Awaitable[Any]]], Tool]:
    """Declare an async tool; Context and AsyncDevice are injected at execution."""
    return Tool.from_callable if fn is None else Tool.from_callable(fn)
