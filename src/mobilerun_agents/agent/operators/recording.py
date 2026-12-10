"""Select run-local recording without taking ownership of the phone."""

from abc import abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol, TypeVar

from mobilerun.core.operator import Operator
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_policy, recording_scope
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class RecordingOperator(Operator):
    """Agent operator that can borrow run evidence for a single invocation."""

    async def do(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        recorder: ActionRecording | None = None,
    ) -> ExecutionResult[T]:
        """Execute using an already-entered recorder."""
        if recorder is None:
            return await super().do(
                device, instruction, output=output, max_steps=max_steps, timeout=timeout
            )
        self.preflight(device)
        return await self._execute(
            device,
            instruction,
            output=output,
            max_steps=max_steps,
            timeout=timeout,
            recorder=recorder,
        )

    @abstractmethod
    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        recorder: ActionRecording | None = None,
    ) -> ExecutionResult[T]: ...


class _Recording(Protocol):
    @property
    def enabled(self) -> bool: ...


class _Config(Protocol):
    @property
    def recording(self) -> _Recording: ...


@asynccontextmanager
async def recording_session(
    device: AsyncDevice,
    record: bool | None,
    config: _Config,
    *,
    recorder: ActionRecording | None = None,
    full_evidence: bool = False,
) -> AsyncIterator[tuple[ActionRecording | None, bool]]:
    """Yield the active recorder and whether we own the recorder."""
    if recorder is not None and recorder.device is not device:
        raise ValueError("A borrowed recorder must use the same device")
    enabled = recording_policy()[0] and (config.recording.enabled if record is None else record)
    with recording_scope(enabled=enabled, by="agent"):
        if not enabled or recorder is not None:
            yield recorder if enabled else None, False
            return
        recording = ScreenRecording if full_evidence else ActionRecording
        async with recording(device, kind="agent", by="agent") as owned:
            yield owned, True
