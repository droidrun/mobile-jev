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
from mobilerun_agents.agent.planner import Planner
from mobilerun_agents.agent.tools import Tool
from mobilerun_agents.agent.workflows.core.state import PlanningState
from mobilerun_agents.agent.workflows.planning import PlanningWorkflow, executor_kind
from mobilerun_agents.config.loader import ConfigLoader

from .consumers import T, execute_workflow
from .recording import RecordingOperator


class PlanningOperator(RecordingOperator):
    """Plan and execute subgoals on the caller's device."""

    def __init__(
        self,
        planner: Planner | None = None,
        executor: ActionSelector | None = None,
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
        self._planner = planner
        self._executor = executor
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
        planner, executor = self._planner, self._executor
        if planner is None or executor is None:
            setup = await default_setup()
            planner = planner or setup.planner
            executor = executor or setup.executor or setup.selector
        if planner is None or executor is None:
            raise ValueError(
                "Pass a planner and executor or configure a planning setup as default."
            )
        state = PlanningState(executor=executor_kind(executor))
        platform = device.info().platform
        child_memory_factory = RunMemory.prepare_children(config, platform, self._memory_blocks)
        return await execute_workflow(
            partial(
                PlanningWorkflow,
                planner,
                executor,
                config=config.agent,
                output=output,
                child_memory_factory=child_memory_factory,
            ),
            config,
            device,
            instruction,
            self._tools,
            output,
            config.agent.planning_max_steps if max_steps is None else max_steps,
            config.agent.workflow_timeout if timeout is None else timeout,
            memory_factory=lambda: RunMemory.for_planner(
                config, state, platform, extra=self._memory_blocks
            ),
            planning=True,
            record=self._record,
            extensions=self.extensions,
            screen_extensions=self._screen_extensions,
            context_supplier=self.context,
            recorder=self._recorder if recorder is None else recorder,
            full_evidence=self._full_evidence,
            mask_screens=self._mask_screens or config.agent.mask_screens,
            mask_recordings=self._mask_recordings or config.recording.mask_recordings,
        )
