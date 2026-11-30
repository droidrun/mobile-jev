from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from mobilerun_agents.agent.tools.declarations.tool import Tool


@runtime_checkable
class ToolProvider(Protocol):
    def tools(self) -> Sequence[Tool]: ...
