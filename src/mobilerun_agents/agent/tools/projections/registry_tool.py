from dataclasses import replace
from typing import Any

from llama_index.core.tools import ToolOutput
from llama_index.core.tools.types import AsyncBaseTool

from ..models.metadata import ActionMetadata


class RegistryTool(AsyncBaseTool):
    """Model-facing projection; actual dispatch belongs to the registry."""

    def __init__(self, metadata: ActionMetadata) -> None:
        self._metadata = metadata

    @property
    def metadata(self) -> ActionMetadata:
        return replace(self._metadata, input_schema=self._metadata.get_parameters_dict())

    def call(self, *args: Any, **kwargs: Any) -> ToolOutput:
        raise TypeError("Use ToolRegistry.execute with a workflow context")

    async def acall(self, *args: Any, **kwargs: Any) -> ToolOutput:
        raise TypeError("Use ToolRegistry.execute with a workflow context")
