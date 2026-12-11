from collections.abc import Iterable
from typing import Any

from llama_index.core.memory import BaseMemoryBlock

from mobilerun_agents.agent.tools.declarations.tool import Tool

from .interfaces import ToolProvider


def block_tools(blocks: Iterable[BaseMemoryBlock[Any]]) -> list[Tool]:
    """Collect tools from configured blocks, preserving their order."""
    tools: list[Tool] = []
    for block in blocks:
        match block:
            case ToolProvider():
                tools.extend(block.tools())
    return tools
