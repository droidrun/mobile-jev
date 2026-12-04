import asyncio

from mobilerun.core.screen import ScreenProvider
from mobilerun.utils.redaction import Redactor
from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.agent.workflows.resources import (
    DeviceResource,
    MemoryResource,
    RunSession,
    SessionResource,
    run_resources,
)
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import fake_device


class Again(Event):
    pass


class Probe(Workflow):
    @step
    async def start(
        self,
        ev: StartEvent,
        device: DeviceResource,
        memory: MemoryResource,
        session: SessionResource,
    ) -> Again:
        self.first = (device, memory, session)
        return Again()

    @step
    async def end(
        self, ev: Again, device: DeviceResource, memory: MemoryResource, session: SessionResource
    ) -> StopEvent:
        assert all(
            actual is expected
            for actual, expected in zip((device, memory, session), self.first, strict=True)
        )
        return StopEvent(result=memory.session_id)


def test_prebuilt_resources_are_injected_per_workflow_and_child():
    async def run():
        device = fake_device()
        first = RunMemory.for_executor(MobileConfig(), "android")
        child = RunMemory.for_executor(MobileConfig(), "android")
        redactor = Redactor()
        screen = StepScreen(ScreenProvider(device, redactor=redactor))
        registry = ToolRegistry.from_tools(
            device, (), MobileConfig().tools, redactor=redactor, screen=screen
        )
        session = RunSession(device, screen, registry, None, redactor)
        parent_flow = Probe(resource_manager=await run_resources(session, first))
        child_flow = Probe(resource_manager=await run_resources(session, child))
        assert await asyncio.gather(parent_flow.run(), child_flow.run()) == [
            first.session_id,
            child.session_id,
        ]
        assert first is not child and first.session_id != child.session_id
        assert parent_flow.first[0] is child_flow.first[0] is device
        assert parent_flow.first[1] is first and child_flow.first[1] is child
        assert parent_flow.first[2] is child_flow.first[2] is session

    asyncio.run(run())
