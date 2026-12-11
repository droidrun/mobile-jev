from collections.abc import Mapping, Sequence
from functools import partial

from mobilerun.core.extensions import Extension
from mobilerun.core.runs import ActionRecording
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice

from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.action_selector.loader import default_setup
from mobilerun_agents.agent.memory import BlockFactory
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.memory.models import NO_MEMORY_BLOCKS
from mobilerun_agents.agent.tools import Tool
from mobilerun_agents.agent.workflows.agent import AgentWorkflow
from mobilerun_agents.config.loader import ConfigLoader

from .consumers import T, execute_workflow
from .recording import RecordingOperator


class AgentOperator(RecordingOperator):
    """Run a direct agent on the caller's device."""

    def __init__(
        self,
        selector: ActionSelector | None = None,
        tools: Sequence[Tool] = (),
        memory_blocks: Mapping[str, BlockFactory] = NO_MEMORY_BLOCKS,
        record: bool | None = None,
        *,
        extensions: Sequence[Extension] = (),
        recorder: ActionRecording | None = None,
        full_evidence: bool = False,
        mask_screens: bool = False,
        mask_recordings: bool = False,
    ) -> None:
        super().__init__(extensions=extensions)
        self._selector = selector
        self._tools = tuple(tools)
        self._memory_blocks = dict(memory_blocks)
        self._record = record
        self._recorder = recorder
        self._full_evidence = full_evidence
        self._mask_screens = mask_screens
        self._mask_recordings = mask_recordings
        self._screen_extensions: tuple[Extension, ...] = ()

    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        recorder: ActionRecording | None = None,
    ) -> ExecutionResult[T]:
        config = ConfigLoader.load()
        selector = self._selector
        if selector is None:
            setup = await default_setup()
            selector = setup.selector or setup.executor
            if selector is None:
                raise ValueError("The default setup has no action selector.")
        return await execute_workflow(
            partial(AgentWorkflow, selector, config=config.agent, output=output),
            config,
            device,
            instruction,
            self._tools,
            output,
            config.agent.max_steps if max_steps is None else max_steps,
            config.agent.workflow_timeout if timeout is None else timeout,
            memory_factory=lambda: RunMemory.for_executor(
                config, device.info().platform, extra=self._memory_blocks
            ),
            record=self._record,
            extensions=self.extensions,
            screen_extensions=self._screen_extensions,
            context_supplier=self.context,
            recorder=self._recorder if recorder is None else recorder,
            full_evidence=self._full_evidence,
            mask_screens=self._mask_screens or config.agent.mask_screens,
            mask_recordings=self._mask_recordings or config.recording.mask_recordings,
        )
