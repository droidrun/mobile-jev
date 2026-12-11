"""Guarded replay with independently verified, versioned step repair."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, nullcontext
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar, Unpack, cast

from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.extensions import Extension, ToolCallInfo, tool_dispatch_guard
from mobilerun.core.operator import Operator
from mobilerun.core.runs import (
    ActionRecording,
    ScreenRecording,
    recording_policy,
    recording_scope,
)
from mobilerun.core.screen import ScreenProvider
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro import (
    MacroMissingExtension,
    MacroStep,
    build_macro,
    load_macro,
    resolve_macro_path,
)
from mobilerun.macro.errors import MacroError, MacroMismatch
from mobilerun.macro.operator import MacroOperator, PlayerOptions
from mobilerun.macro.player import MacroPlayer
from mobilerun.macro.utils import compare_states
from mobilerun.models.recording import RECORDING_SCHEMA_VERSION, RunStatus, RunStep
from mobilerun.models.results import ExecutionResult
from mobilerun.utils.prompts import PromptLoader
from mobilerun_core import AsyncDevice, DeviceDisconnectedError
from pydantic import BaseModel, ValidationError

from mobilerun_agents.agent.action_selector.loader import default_setup
from mobilerun_agents.agent.approval import IndexedTapApproval
from mobilerun_agents.agent.operators.recording import RecordingOperator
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
                schema_version=RECORDING_SCHEMA_VERSION,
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
        mask_screens: bool = False,
        mask_recordings: bool = False,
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
        self._mask_screens = mask_screens
        self._mask_recordings = mask_recordings

    async def _handoff(
        self,
        device: AsyncDevice,
        prompt: str,
        deadline: asyncio.Timeout,
        remaining: int | None,
        recorder: ActionRecording | None,
        output: type[T] | None = None,
    ) -> ExecutionResult[T]:
        # A missing fingerprint can also indicate secure UI, so do not send
        # an unverified screen (or its screenshot) to a model.
        credentials = tuple(
            extension
            for extension in (recorder.extensions if recorder is not None else self.extensions)
            if isinstance(extension, CredentialProvider)
        )
        try:
            screen = await ScreenProvider(device, extensions=credentials, mask=True).observe(
                screenshot=False
            )
        except (DeviceDisconnectedError, OSError, NotImplementedError):
            screen = None
        if screen is None or screen.fingerprint is None or screen.has_password_fields:
            return ExecutionResult(
                success=False,
                answer=_HANDOFF_REFUSED,
                device=type(device).__name__,
            )
        agent = self._agent
        effective_config = self._config or ConfigLoader.load()
        mask_screens = self._mask_screens or effective_config.agent.mask_screens
        mask_recordings = self._mask_recordings or effective_config.recording.mask_recordings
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
            from mobilerun_agents.agent.operators import AgentOperator, PlanningOperator

            if credentials or mask_screens or mask_recordings:
                if type(agent) not in (AgentOperator, PlanningOperator):
                    return ExecutionResult(
                        success=False,
                        answer="Masked or credential-aware handoff requires a built-in agent",
                        device=type(device).__name__,
                    )
                agent = cast(AgentOperator | PlanningOperator, agent).with_masking(
                    screen_extensions=credentials,
                    mask_screens=mask_screens,
                    mask_recordings=mask_recordings,
                )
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
        config = self._config or ConfigLoader.load()
        mask_recordings = self._mask_recordings or config.recording.mask_recordings
        if enabled is None:
            enabled = get_agent_settings().MOBILERUN_AGENT_RECORDING_ENABLED
        if enabled is None:
            enabled = config.recording.enabled
        recording = enabled and recording_policy()[0]
        extensions = (
            *self.extensions,
            *(
                extension
                for extension in (self._agent.extensions if self._agent is not None else ())
                if isinstance(extension, CredentialProvider)
                and not any(extension is replay for replay in self.extensions)
            ),
        )
        if self._recorder is not None and self._recorder.device is not device:
            raise ValueError("Macro recorder belongs to a different device")
        if self._recorder is not None:
            for extension in extensions:
                if isinstance(extension, CredentialProvider) and not any(
                    extension is covered for covered in self._recorder.extensions
                ):
                    raise ValueError(
                        f"Borrowed recorder does not cover credential extension '{extension.name}'"
                    )
        credential_dispatched = False
        recorder = self._recorder if recording else None
        owned = recording and recorder is None
        if owned:
            if any(step.after is not None for step in selected):
                recorder = ScreenRecording(
                    device,
                    kind="macro_replay",
                    source_macro=str(target),
                    by="macro",
                    extensions=extensions,
                    mask=mask_recordings,
                )
            else:
                recorder = ActionRecording(
                    device,
                    kind="macro_replay",
                    source_macro=str(target),
                    by="macro",
                    extensions=extensions,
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

        player = MacroPlayer(device, extensions=self.extensions, **self.player_options)
        deadline = asyncio.timeout(timeout)
        failure = "Macro replay failed"
        async with deadline, AsyncExitStack() as replay:
            replay.enter_context(recording_scope(enabled=recording))

            async def run_step(step: MacroStep, play: Callable[[], Awaitable[None]]) -> bool:
                nonlocal active_step, run_dir, used, credential_dispatched, extension_dispatched
                nonlocal failure, repaired, publishable
                active_step = step.i
                if recorder is not None and run_dir is None:
                    if owned:
                        await replay.enter_async_context(
                            _owned_recording(recorder, deadline, lambda: (status, active_step))
                        )
                    run_dir = recorder.start_run()
                is_credential = step.action.scope == "extension" and str(
                    step.action.arguments.get("name", "")
                ).endswith(".type_secret")
                remaining = None if max_steps is None else max_steps - used
                if remaining is not None and remaining <= 0:
                    failure = "Macro replay ran out of steps"
                    return False
                attempt_ids: list[int] = []
                capture = (
                    recorder.collect_steps() if recorder is not None else nullcontext(attempt_ids)
                )
                try:
                    with capture as attempt_ids, recording_scope(by="macro"):
                        await play()
                except MacroMissingExtension as missing:
                    failure = str(missing)
                    return False
                except MacroMismatch as mismatch:
                    dispatched = mismatch.phase != "before"
                    if dispatched:
                        credential_dispatched |= is_credential
                        used += 1
                        extension_dispatched |= step.action.scope == "extension"
                    reason = None
                    if credential_dispatched:
                        reason = "credential replay may have left sensitive input visible"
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
                        failure = f"{mismatch}; repair refused: {reason}"
                        return False
                    assert step.after is not None and recorder is not None and run_dir is not None
                    entry_matches = not dispatched or (
                        step.before is not None
                        and compare_states(
                            step.before,
                            await player.get_current_fingerprint(),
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
                        )
                    used += max(repair.steps or 0, len(repair_ids))
                    if not repair.success or (max_steps is not None and used > max_steps):
                        failure = f"{mismatch}; agent repair failed"
                        return False
                    if not repair_ids:
                        failure = f"{mismatch}; agent repair was not recorded"
                        return False
                    if not compare_states(
                        step.after,
                        await player.get_current_fingerprint(),
                        player.state_threshold,
                    ):
                        failure = f"{mismatch}; repair did not reach the target fingerprint"
                        return False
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
                    credential_dispatched |= is_credential
                    used += 1
                    extension_dispatched |= step.action.scope == "extension"
                    splice.append(step)
                return True

            if not await player.replay_macro(
                steps, start_from_step=self.start_from_step, max_steps=max_steps, run_step=run_step
            ):
                return result(False, failure)
            active_step = None
            value = None
            answer = "Macro replay completed"
            if output is not None:
                if credential_dispatched:
                    return result(False, "Output extraction refused after credential replay")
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
                        device, prompt, deadline, remaining, recorder, output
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
                        json.dumps(payload), strict=True, by_name=True
                    )
                except (ValueError, TypeError):
                    return result(False, "Macro output extraction failed")
                answer = extraction.answer or answer
            if repaired:
                version = None
                if publishable and run_dir is not None and not extension_dispatched:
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
