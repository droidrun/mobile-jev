"""Expand the registry into fixed options for decision models."""

from collections.abc import Sequence

from llama_index.core.tools import BaseTool

from ..models.metadata import ActionMetadata, Source
from .exceptions import ATOMIC_EXCEPTIONS, _AtomicInput
from .schema import AtomicTool, from_schema

__all__ = ["expand_atomic_tools", "AtomicTool"]


def has_device_atomic_exception(member: BaseTool) -> bool:
    return is_native_tool(member) and member.metadata.get_name() in ATOMIC_EXCEPTIONS


def is_native_tool(member: BaseTool) -> bool:
    match member.metadata:
        case ActionMetadata(source=Source.DEVICE):
            return True
        case _:
            return False


async def expand_atomic_tools(
    members: Sequence[BaseTool],
    inputs: _AtomicInput,
) -> tuple[AtomicTool, ...]:
    options: list[AtomicTool] = []
    for member in sorted(
        members,
        key=lambda member: (member.metadata.get_name() == "complete", member.metadata.get_name()),
    ):
        name = member.metadata.get_name()
        match member.metadata:
            case ActionMetadata(source=source) if source not in {Source.AGENT, Source.DEVICE}:
                # A compiled alias has no model-supplied arguments. Inherited sensitivity
                # still protects its dispatch, not the public name of the choice.
                options.extend(
                    from_schema(member, inputs.tools, inputs.decision, zero_args_only=True)
                )
            case ActionMetadata(sensitive_parameters=sensitive) if sensitive:
                continue
            case _ if name == "complete" or has_device_atomic_exception(member):
                options.extend(await ATOMIC_EXCEPTIONS[name](inputs))
            case _:
                options.extend(from_schema(member, inputs.tools, inputs.decision))
    return tuple(options)
