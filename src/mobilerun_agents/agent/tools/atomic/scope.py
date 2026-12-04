"""Translate exposed tool metadata into a core action scope."""

from typing import Literal

from llama_index.core.tools import BaseTool

from ..models.metadata import ActionMetadata, Source


def action_scope(member: BaseTool | None) -> Literal["device", "tool", "extension"]:
    """Distinguish native device verbs, extension tools, and agent tools."""
    if member is not None and isinstance(member.metadata, ActionMetadata):
        match member.metadata.source:
            case Source.DEVICE:
                return "device"
            case str(source) if source.startswith("extension:"):
                return "extension"
    return "tool"
