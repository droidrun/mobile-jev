"""Guarded replay with independently verified, versioned step repair."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, nullcontext
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar, Unpack

from mobilerun.core.extensions import Extension, ToolCallInfo, tool_dispatch_guard
from mobilerun.core.operator import Operator
from mobilerun.core.runs import (
    ActionRecording,
    ScreenRecording,
    observation_fingerprint,
    recording_policy,
    recording_scope,
)
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro import MacroStep, build_macro, load_macro, resolve_macro_path
from mobilerun.macro.errors import MacroError, MacroHandoffRefused, MacroMismatch
from mobilerun.macro.operator import MacroOperator, PlayerOptions
from mobilerun.macro.player import MacroPlayer
from mobilerun.macro.utils import compare_states, has_masked_arguments
from mobilerun.models import Fingerprint
from mobilerun.models.recording import RunStatus, RunStep
from mobilerun.models.results import ExecutionResult
from mobilerun.utils.prompts import PromptLoader
from mobilerun.utils.redaction import Redactor, secret_scope
from mobilerun_core import AsyncDevice, DeviceDisconnectedError
from pydantic import BaseModel, ValidationError

from mobilerun_agents.agent.action_selector.loader import default_setup
from mobilerun_agents.agent.approval import IndexedTapApproval
from mobilerun_agents.agent.operators.recording import RecordingOperator
from mobilerun_agents.agent.workflows.core.privacy import mask_value
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.settings import get_agent_settings
from mobilerun_agents.config.user_config import MobileConfig

from .paths import macro_identity

_PROMPTS = Path(__file__).resolve().parents[1] / "assets/prompts/agent_macro"
_LOG = logging.getLogger("mobilerun-macro")
_HANDOFF_REFUSED = "Device screen could not be verified safe for handoff"
T = TypeVar("T", bound=BaseModel)


def _deny_handoff_commerce(_call: ToolCallInfo) -> None:
    # Neither alias nor canonical name proves that a tool is nonbillable.
    raise ToolInvocationError("Commerce is disabled during macro agent handoff")


async def _fingerprint(device: AsyncDevice, redactor: Redactor) -> Fingerprint | None:
    try:
        return observation_fingerprint(await device.observe(screenshot=False), redactor=redactor)
    except (DeviceDisconnectedError, OSError, NotImplementedError):
        return None


@asynccontextmanager
async def _owned_recording(
    recorder: ActionRecording,
    deadline: asyncio.Timeout,
    outcome: Callable[[], tuple[RunStatus, int | None]],
) -> AsyncIterator[None]:
    async with recorder:
        try:
            yield
        except (asyncio.CancelledError, KeyboardInterrupt):
            recorder.finish(
                "failed" if deadline.expired() else "cancelled", failed_step=outcome()[1]
            )
            raise
        except BaseException:
            recorder.finish("failed", failed_step=outcome()[1])
            raise
        else:
            status, active_step = outcome()
            recorder.finish(status, failed_step=active_step)


def _repair_rows(run_dir: Path, step_ids: list[int]) -> list[RunStep]:
    collected = set(step_ids)
    with (run_dir / "steps.jsonl").open(encoding="utf-8") as file:
        return [row for line in file if (row := RunStep.model_validate_json(line)).i in collected]


def _publish(target: Path, run_dir: Path, steps: list[MacroStep]) -> Path:
    # Keep unmodified source rows (including their guards, annotations, and vault references).
    # The audit trail is separate and still contains failed attempts.
    name, version = macro_identity(target)
    now = datetime.now(timezone.utc)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir) as splice:
        for i, step in enumerate(steps, 1):
            row = RunStep(
                schema_version=2,
                i=i,
                started_at=now,
                finished_at=now,
                action=step.action,
                ok=True,
                before=step.before,
                after=step.after,
                note=step.note,
                target=step.target,
                by="macro",
            )
            splice.write(row.model_dump_json() + "\n")
        splice.flush()
        return build_macro(Path(splice.name), name, after_version=version)


class MacroAgentOperator(MacroOperator):
    """Replay a versioned macro on a caller-owned device, repairing one step at a time."""

    def __init__(
        self,
        macro_file: str | Path | None = None,
        agent: Operator | None = None,
        config: MobileConfig | None = None,
        start_from_step: int = 0,
        record: bool | None = None,
        *,
        extensions: Sequence[Extension] = (),
        recorder: ActionRecording | None = None,
        indexed_tap_approval: IndexedTapApproval | None = None,
        **player_options: Unpack[PlayerOptions],
    ) -> None:
        super().__init__(
            macro_file, start_from_step=start_from_step, extensions=extensions, **player_options
        )
        self._agent = agent
        self._config = config
        self._record = record
        self._recorder = recorder
        self._indexed_tap_approval = indexed_tap_approval

    async def _handoff(
        self,
        device: AsyncDevice,
        prompt: str,
        deadline: asyncio.Timeout,
        remaining: int | None,
        recorder: ActionRecording | None,
        redactor: Redactor,
        output: type[T] | None = None,
    ) -> ExecutionResult[T]:
        # A missing fingerprint can also indicate secure UI, so do not send
        # an unverified screen (or its screenshot) to a model.
        if redactor.sensitive_ui or await _fingerprint(device, redactor) is None:
            return ExecutionResult(
                success=False,
                answer=_HANDOFF_REFUSED,
                device=type(device).__name__,
            )
        agent = self._agent
        approval = self._indexed_tap_approval
        config = self._config if agent is None else None
        if agent is None and approval is not None and config is None:
            config = ConfigLoader.load()
        elif agent is not None and agent.extensions:
            excluded = {name for tool in agent.tools() for name in (tool.name, tool.canonical_name)}
            config = ConfigLoader.load()
            tools = config.tools.model_copy(
                update={"exclude": sorted(set(config.tools.exclude or ()) | excluded)}
            )
            config = config.model_copy(update={"tools": tools})
        with (
            ConfigLoader.override(config) if config is not None else nullcontext(),
            recording_scope(by="agent"),
            tool_dispatch_guard(_deny_handoff_commerce),
            ExitStack() as scopes,
        ):
            if agent is None:
                from mobilerun_agents.agent.operators import AgentOperator

                selector = None
                if approval is not None:
                    # Use exactly the selector whose tap policy we checked.
                    setup = await default_setup()
                    selector = setup.selector or setup.executor
                    if selector is None:
                        raise ValueError("The default setup has no action selector.")
                    if approval.offers_indexed_taps(selector, ConfigLoader.load().tools):
                        scopes.enter_context(approval.arm(device))
                # The replay catalog is not the handoff catalog; do not pass extensions.
                agent = AgentOperator(selector=selector, record=recorder is not None)
            end = deadline.when()
            timeout = None if end is None else max(0.0, end - asyncio.get_running_loop().time())
            if isinstance(agent, RecordingOperator):
                return await agent.do(
                    device,
                    prompt,
                    output=output,
                    max_steps=remaining,
                    timeout=timeout,
                    recorder=recorder,
                    redactor=redactor,
                )
            return await agent.do(
                device, prompt, output=output, max_steps=remaining, timeout=timeout
            )

    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        if self.start_from_step < 0 or (max_steps is not None and max_steps < 0):
            raise MacroError("Step limits must not be negative")
        target = resolve_macro_path(self.macro_file or instruction)
        steps = load_macro(target)
        end = None if max_steps is None else self.start_from_step + max_steps
        selected = steps[self.start_from_step : end]
        device_name = type(device).__name__
        enabled = self._record
        if enabled is None:
            enabled = get_agent_settings().MOBILERUN_AGENT_RECORDING_ENABLED
        if enabled is None:
            enabled = (self._config or ConfigLoader.load()).recording.enabled
        recording = enabled and recording_policy()[0]
        if self._recorder is not None and self._recorder.device is not device:
            raise ValueError("Macro recorder belongs to a different device")
        redactor = self._recorder.redactor if self._recorder is not None else Redactor()
        recorder = self._recorder if recording else None
        owned = recording and recorder is None
        if owned:
            mode = (
                ScreenRecording
                if any(step.after is not None for step in selected)
                else ActionRecording
            )
            recorder = mode(
                device,
                kind="macro_replay",
                source_macro=str(target),
                by="macro",
                redactor=redactor,
            )
        status: RunStatus = "failed"
        active_step: int | None = None
        run_dir: Path | None = None
        used = 0
        extension_dispatched = False
        repaired = False
        publishable = selected == steps
        splice: list[MacroStep] = []

        def result(success: bool, answer: str, value: T | None = None) -> ExecutionResult[T]:
            return ExecutionResult(
                success=success,
                answer=answer,
                output=value,
                steps=used,
                device=device_name,
                trajectory_path=str(run_dir) if run_dir is not None else None,
            )

        player = MacroPlayer(
            device, extensions=self.extensions, recorder=recorder, **self.player_options
        )
        deadline = asyncio.timeout(timeout)
        async with deadline, AsyncExitStack() as replay:
            replay.enter_context(recording_scope(enabled=recording))
            replay.enter_context(secret_scope(redactor=redactor))
            replay.enter_context(player.replay_scope())
            await player.replay_macro(steps, max_steps=0)
            if owned and recorder is not None:
                await replay.enter_async_context(
                    _owned_recording(recorder, deadline, lambda: (status, active_step))
                )
            if recorder is not None and selected:
                run_dir = recorder.start_run()
            for position, step in enumerate(selected):
                active_step = step.i
                remaining = None if max_steps is None else max_steps - used
                if remaining is not None and remaining <= 0:
                    return result(False, "Macro replay ran out of steps")
                if position:
                    await asyncio.sleep(player.delay_between_actions)
                attempt_ids: list[int] = []
                capture = (
                    recorder.collect_steps() if recorder is not None else nullcontext(attempt_ids)
                )
                try:
                    with (
                        capture as attempt_ids,
                        recording_scope(by="macro", enabled=not player.tainted),
                    ):
                        try:
                            await player.play_step(step)
                        finally:
                            if player.tainted:
                                redactor.mark_sensitive()
                except (MacroHandoffRefused, MacroMismatch) as mismatch:
                    dispatched = mismatch.phase != "before"
                    if dispatched:
                        used += 1
                        extension_dispatched |= step.action.scope == "extension"
                    if isinstance(mismatch, MacroHandoffRefused):
                        return result(False, _HANDOFF_REFUSED)
                    reason = None
                    if player.tainted:
                        reason = "credential replay may have left sensitive input visible"
                    elif redactor.sensitive_ui:
                        reason = "device may contain sensitive input"
                    elif step.after is None:
                        reason = 'no after fingerprint; record the macro with capture="full"'
                    elif extension_dispatched or step.action.scope == "extension":
                        reason = "commerce may have been dispatched or is required by this step"
                    elif recorder is None or run_dir is None:
                        reason = "recording is disabled"
                    elif dispatched and not attempt_ids:
                        reason = "the dispatched attempt was not recorded"
                    elif max_steps is not None and used >= max_steps:
                        reason = "step budget exhausted"
                    if reason is not None:
                        return result(False, f"{mismatch}; repair refused: {reason}")
                    assert step.after is not None and recorder is not None and run_dir is not None
                    entry_matches = not dispatched or (
                        step.before is not None
                        and compare_states(
                            step.before,
                            await _fingerprint(device, redactor),
                            player.state_threshold,
                        )
                    )
                    prompt = await PromptLoader.load_prompt(
                        str(_PROMPTS / "diverged.jinja2"),
                        {"step": step.i, "target": step.after.model_dump_json()},
                    )
                    with recorder.collect_steps() as repair_ids:
                        repair: ExecutionResult[BaseModel] = await self._handoff(
                            device,
                            prompt,
                            deadline,
                            None if max_steps is None else max_steps - used,
                            recorder,
                            redactor,
                        )
                    used += max(repair.steps or 0, len(repair_ids))
                    if not repair.success or (max_steps is not None and used > max_steps):
                        return result(False, f"{mismatch}; agent repair failed")
                    if not repair_ids:
                        return result(False, f"{mismatch}; agent repair was not recorded")
                    if not compare_states(
                        step.after,
                        await _fingerprint(device, redactor),
                        player.state_threshold,
                    ):
                        return result(
                            False, f"{mismatch}; repair did not reach the target fingerprint"
                        )
                    repaired = True
                    repair_rows = _repair_rows(run_dir, repair_ids)
                    extension_dispatched |= any(
                        row.action.scope == "extension" for row in repair_rows
                    )
                    rows = [row for row in repair_rows if row.ok]
                    if (
                        extension_dispatched
                        or not rows
                        or mismatch.phase == "action"
                        or not entry_matches
                        or len(repair_rows) != len(repair_ids)
                        or any(row.before is None or row.after is None for row in rows)
                        or any(has_masked_arguments(row.action.arguments) for row in rows)
                        or not compare_states(step.after, rows[-1].after, player.state_threshold)
                        or any(
                            previous.after is None
                            or not compare_states(
                                previous.after, nxt.before, player.state_threshold
                            )
                            for previous, nxt in pairwise(rows)
                        )
                        or any(
                            not row.ok and (row.before is None or row.before != row.after)
                            for row in repair_rows
                        )
                        or (
                            dispatched
                            and (
                                step.before is None
                                or not compare_states(
                                    step.before, rows[0].before, player.state_threshold
                                )
                            )
                        )
                    ):
                        publishable = False
                    if rows:
                        # The last action must re-establish the original, verified postcondition.
                        rows[-1] = rows[-1].model_copy(update={"after": step.after})
                        splice.extend(MacroStep.from_run_step(row) for row in rows)
                else:
                    used += 1
                    extension_dispatched |= step.action.scope == "extension"
                    splice.append(step)
            active_step = None
            value = None
            answer = "Macro replay completed"
            if output is not None:
                if player.tainted:
                    return result(False, "Output extraction refused after credential replay")
                if redactor.sensitive_ui:
                    return result(
                        False, "Output extraction refused: device may contain sensitive input"
                    )
                remaining = None if max_steps is None else max_steps - used
                if remaining is not None and remaining <= 0:
                    return result(False, "Macro replay ran out of steps before output extraction")
                goal = (
                    instruction
                    if self.macro_file
                    else await PromptLoader.load_prompt(str(_PROMPTS / "fallback_goal.jinja2"))
                )
                prompt = await PromptLoader.load_prompt(
                    str(_PROMPTS / "extract.jinja2"), {"goal": goal}
                )
                extraction_ids: list[int] = []
                with (
                    recorder.collect_steps()
                    if recorder is not None
                    else nullcontext(extraction_ids)
                ) as extraction_ids:
                    extraction = await self._handoff(
                        device, prompt, deadline, remaining, recorder, redactor, output
                    )
                used += max(extraction.steps or 0, len(extraction_ids))
                if not extraction.success or (max_steps is not None and used > max_steps):
                    return result(False, "Macro output extraction failed")
                if not isinstance(extraction.output, BaseModel):
                    return result(False, "Macro output extraction failed")
                try:
                    payload = extraction.output.model_dump(
                        mode="json", round_trip=True, warnings=False
                    )
                    value = output.model_validate_json(
                        json.dumps(mask_value(payload, redactor)), strict=True, by_name=True
                    )
                except (ValueError, TypeError):
                    return result(False, "Macro output extraction failed")
                answer = redactor.redact(extraction.answer) if extraction.answer else answer
            if repaired:
                version = None
                if (
                    publishable
                    and run_dir is not None
                    and not extension_dispatched
                    and not redactor.sensitive_ui
                ):
                    try:
                        await player.replay_macro(splice, max_steps=0)
                        if owned and recorder is not None:
                            recorder.finish("succeeded")
                        version = _publish(target, run_dir, splice)
                    except (MacroError, OSError, ValidationError):
                        pass
                if version is None:
                    answer = "Macro recovered; a new version was not published"
                    _LOG.warning(answer)
                else:
                    answer = f"Macro repaired and published as {version.name}"
                    _LOG.info(answer)
            status = "succeeded"
            return result(True, answer, value)
