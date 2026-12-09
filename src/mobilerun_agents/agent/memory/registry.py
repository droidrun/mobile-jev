"""Discover and build memory blocks without mutable registration."""

from collections.abc import Mapping
from dataclasses import replace
from importlib.metadata import EntryPoint
from types import MappingProxyType
from typing import Any

from llama_index.core.memory import BaseMemoryBlock
from mobilerun.addons import plugins
from mobilerun.errors import PluginAPIVersionError

from .blocks.unavailable import UnavailableBlock
from .models import BlockContext, BlockFactory
from .utils.blocks.builtin import BUILTIN

_GROUP = "mobilerun.memory_blocks"


def _source(name: str, installed: Mapping[str, EntryPoint]) -> str:
    if name in BUILTIN:
        return "built-in"
    if name in installed:
        return f"entry point {installed[name].value}"
    return "operator-supplied factory"


def configured_blocks(
    context: BlockContext, extra: Mapping[str, BlockFactory]
) -> list[BaseMemoryBlock[Any]]:
    """Build configured blocks in order, omitting unavailable platform-specific blocks."""
    installed = plugins.discover(_GROUP)
    for name in installed.keys() & BUILTIN.keys():
        raise ValueError(
            f"Memory block entry point {installed[name].value} reuses the built-in name {name!r}"
        )
    available = {**BUILTIN, **{name: None for name in installed}}
    for name, extra_factory in extra.items():
        if name in available:
            raise ValueError(
                f"Operator-supplied memory block {name!r} conflicts with {_source(name, installed)}"
            )
        available[name] = extra_factory

    section = context.role_config
    blocks: list[BaseMemoryBlock[Any]] = []
    for name in section.blocks:
        if name not in available:
            choices = ", ".join(f"{key} ({_source(key, installed)})" for key in sorted(available))
            raise ValueError(f"Unknown memory block {name!r}. Available names: {choices}")
        source = _source(name, installed)
        options = MappingProxyType(section.options.get(name, {}))
        factory = available[name]
        if name in installed:
            try:
                factory = plugins.load_entry(installed[name])
            except PluginAPIVersionError:
                raise
            except Exception as exc:
                raise ValueError(f"Cannot load memory block {name!r} from {source}: {exc}") from exc
            if not callable(factory):
                raise ValueError(
                    f"Memory block {name!r} from {source} must export a callable factory"
                )
        assert factory is not None
        try:
            block = factory(replace(context, options=options))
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
