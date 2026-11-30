from dataclasses import dataclass

from opentelemetry.trace import Span


@dataclass
class RunTrace:
    _root: Span | None

    def finish(self, success: bool, steps: int) -> None:
        if self._root is not None:
            self._root.set_attributes({"agent.success": success, "agent.steps": steps})
