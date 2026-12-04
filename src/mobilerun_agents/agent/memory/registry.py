"""Discover and build memory blocks without mutable registration."""

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from importlib import metadata
from types import MappingProxyType
from typing import Any

from llama_index.core.memory import BaseMemoryBlock

from .blocks.unavailable import UnavailableBlock
from .models import BlockContext, BlockFactory
from .utils.blocks.builtin import BUILTIN

_GROUP = "mobilerun.memory_blocks"


@cache
def _installed() -> tuple[Mapping[str, tuple[BlockFactory, str]], str | None]:
    """Cache discovery failures too, so a bad plugin is not imported again on each run."""
    registered: dict[str, tuple[BlockFactory, str]] = {}
    for entry in metadata.entry_points(group=_GROUP):
        name = entry.name
        source = f"entry point {entry.value}"
        if distribution := getattr(entry, "dist", None):
            source += f" ({distribution.name})"
        if name in BUILTIN:
            return {}, f"Memory block {source} reuses the built-in name {name!r}"
        if name in registered:
            return (
                {},
                f"Memory block {name!r} is registered by both {registered[name][1]} and {source}",
            )
        try:
            factory = entry.load()
        except Exception as exc:
            return {}, f"Cannot load memory block {name!r} from {source}: {exc}"
        if not callable(factory):
            return {}, f"Memory block {name!r} from {source} must export a callable factory"
        registered[name] = factory, source
    return MappingProxyType(registered), None


def _source(name: str, installed: Mapping[str, tuple[BlockFactory, str]]) -> str:
    if name in BUILTIN:
        return "built-in"
    if name in installed:
        return installed[name][1]
    return "operator-supplied factory"


def configured_blocks(
    context: BlockContext, extra: Mapping[str, BlockFactory]
) -> list[BaseMemoryBlock[Any]]:
    """Build configured blocks in order, omitting unavailable platform-specific blocks."""
    installed, error = _installed()
    if error is not None:
        raise ValueError(error)
    available = {**BUILTIN, **{name: factory for name, (factory, _) in installed.items()}}
    for name, factory in extra.items():
        if name in available:
            raise ValueError(
                f"Operator-supplied memory block {name!r} conflicts with {_source(name, installed)}"
            )
        available[name] = factory

    section = context.role_config
    blocks: list[BaseMemoryBlock[Any]] = []
    for name in section.blocks:
        if name not in available:
            choices = ", ".join(f"{key} ({_source(key, installed)})" for key in sorted(available))
            raise ValueError(f"Unknown memory block {name!r}. Available names: {choices}")
        source = _source(name, installed)
        options = MappingProxyType(section.options.get(name, {}))
        try:
            block = available[name](replace(context, options=options))
        except Exception as exc:
            raise ValueError(f"Cannot build memory block {name!r} from {source}: {exc}") from exc
        if not isinstance(block, BaseMemoryBlock):
            raise ValueError(
                f"Memory block {name!r} from {source} did not return a BaseMemoryBlock"
            )
        if block.name != name:
            raise ValueError(
                f"Memory block {name!r} from {source} returned a block named {block.name!r}"
            )
        if not isinstance(block, UnavailableBlock):
            blocks.append(block)
    return blocks
