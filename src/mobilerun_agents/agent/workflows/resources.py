"""Inject one live run session and workflow-local memory into LlamaIndex."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from llama_index.core.memory import Memory
from mobilerun.core.runs import ActionRecording
from mobilerun.models.context import ContextItem
from mobilerun.utils.redaction import Redactor
from mobilerun_core import AsyncDevice
from workflows.resource import Resource, ResourceManager

from .core.privacy import mask_value
from .core.snapshot import StepScreen, StepSnapshot

if TYPE_CHECKING:
    from mobilerun_agents.agent.tools.registry import ToolRegistry


ContextSupplier = Callable[[], Awaitable[Sequence[ContextItem]]]


def screen_location(snapshot: StepSnapshot) -> tuple[str | None, str | None]:
    package = snapshot.ui.phone_state.get("packageName")
    activity = snapshot.ui.phone_state.get("activityName")
    return package if isinstance(package, str) else None, (
        activity if isinstance(activity, str) else None
    )


@dataclass(frozen=True)
class RunSession:
    device: AsyncDevice
    screen: StepScreen
    registry: "ToolRegistry"
    recorder: ActionRecording | None
    redactor: Redactor
    context_supplier: ContextSupplier | None = None

    @property
    def platform(self) -> str:
        return self.device.info().platform

    async def observe(self, *, screenshot: bool | None = None) -> StepSnapshot:
        items = await self.context_supplier() if self.context_supplier is not None else ()
        context = [
            ContextItem(
                self.redactor.redact(item.source),
                self.redactor.redact(item.kind),
                {
                    self.redactor.redact(key): mask_value(value, self.redactor)
                    for key, value in item.data.items()
                },
            )
            for item in items
        ]
        return await self.screen.observe(screenshot=screenshot, device_context=context)


def _device() -> AsyncDevice:
    raise RuntimeError("Bind the run's device with run_resources()")


def _memory() -> Memory:
    raise RuntimeError("Bind the run's memory with run_resources()")


def _session() -> RunSession:
    raise RuntimeError("Bind the run session with run_resources()")


_device_resource = Resource(_device)
_memory_resource = Resource(_memory)
_session_resource = Resource(_session)

DeviceResource = Annotated[AsyncDevice, _device_resource]
MemoryResource = Annotated[Memory, _memory_resource]
SessionResource = Annotated[RunSession, _session_resource]


async def run_resources(session: RunSession, memory: Memory) -> ResourceManager:
    manager = ResourceManager()
    await manager.set(_device_resource.name, session.device)
    await manager.set(_memory_resource.name, memory)
    await manager.set(_session_resource.name, session)
    return manager
