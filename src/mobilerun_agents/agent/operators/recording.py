"""Select run-local recording without taking ownership of the phone."""

from abc import abstractmethod
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from copy import copy
from typing import Protocol, Self, TypeVar

from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_policy, recording_scope
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class RecordingOperator(Operator):
    """Agent operator that can borrow run evidence for a single invocation."""

    _screen_extensions: tuple[Extension, ...]
    _mask_screens: bool
    _mask_recordings: bool

    def with_masking(
        self,
        *,
        screen_extensions: Sequence[Extension] = (),
        mask_screens: bool = False,
        mask_recordings: bool = False,
    ) -> Self:
        """Copy the operator with extra screen-only credentials and masking enabled."""
        cloned = copy(self)
        cloned._screen_extensions = (*self._screen_extensions, *screen_extensions)
        cloned._mask_screens = self._mask_screens or mask_screens
        cloned._mask_recordings = self._mask_recordings or mask_recordings
        return cloned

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
    mask_recordings: bool = False,
    extensions: Sequence[Extension] = (),
) -> AsyncIterator[tuple[ActionRecording | None, bool]]:
    """Yield the active recorder and whether we own the recorder."""
    if recorder is not None and recorder.device is not device:
        raise ValueError("A borrowed recorder must use the same device")
    if recorder is not None:
        for extension in extensions:
            if isinstance(extension, CredentialProvider) and not any(
                extension is covered for covered in recorder.extensions
            ):
                raise ValueError(
                    f"Borrowed recorder does not cover credential extension '{extension.name}'"
                )
    enabled = recording_policy()[0] and (config.recording.enabled if record is None else record)
    with recording_scope(enabled=enabled, by="agent"):
        if not enabled or recorder is not None:
            yield recorder if enabled else None, False
            return
        recording = (
            ScreenRecording(
                device, kind="agent", by="agent", extensions=extensions, mask=mask_recordings
            )
            if full_evidence
            else ActionRecording(device, kind="agent", by="agent", extensions=extensions)
        )
        async with recording as owned:
            yield owned, True
