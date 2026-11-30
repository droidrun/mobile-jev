from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any, overload

from .tool import Tool


@overload
def tool(
    fn: Callable[..., Awaitable[Any]], sensitive_parameters: frozenset[str] = frozenset()
) -> Tool: ...


@overload
def tool(
    fn: None = None, sensitive_parameters: frozenset[str] = frozenset()
) -> Callable[[Callable[..., Awaitable[Any]]], Tool]: ...


def tool(
    fn: Callable[..., Awaitable[Any]] | None = None,
    sensitive_parameters: frozenset[str] = frozenset(),
) -> Tool | Callable[[Callable[..., Awaitable[Any]]], Tool]:
    """Declare an async tool; Context and AsyncDevice are injected at execution."""
    return (
        partial(Tool.from_callable, sensitive_parameters=sensitive_parameters)
        if fn is None
        else Tool.from_callable(fn, sensitive_parameters)
    )
