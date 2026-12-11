"""Bind the latest model projection to its live device observation."""

from collections.abc import Sequence
from uuid import UUID, uuid4

from mobilerun.core.screen import ScreenProvider, ScreenSnapshot
from mobilerun.models.context import ContextItem
from mobilerun_core import UnsupportedOperation

from .step import StepSnapshot


class StepScreen:
    """Run-local binding between the latest prompt and its native evidence."""

    def __init__(self, provider: ScreenProvider) -> None:
        self._provider = provider
        self._binding: UUID | None = None
        self._live: ScreenSnapshot | None = None
        self._image_attempted = False

    async def observe(
        self, *, screenshot: bool | None = None, device_context: Sequence[ContextItem] = ()
    ) -> StepSnapshot:
        live = await self._provider.observe(screenshot=screenshot)
        snapshot = StepSnapshot.from_screen(live, device_context=device_context)
        self._live = live
        self._binding = snapshot._binding = uuid4()
        self._image_attempted = screenshot is True or live.ui.geometry.model_size is not None
        return snapshot

    def current(self, snapshot: StepSnapshot) -> ScreenSnapshot | None:
        """Return evidence only for the active, in-process projection."""
        if snapshot._binding is not None and snapshot._binding == self._binding:
            return self._live
        return None

    async def with_image(
        self, snapshot: StepSnapshot
    ) -> tuple[StepSnapshot, ScreenSnapshot | None]:
        """Read a fresh image together with its own tree; never mix observations."""
        live = self.current(snapshot)
        if live is not None and self._image_attempted:
            return snapshot, live
        try:
            fresh = await self.observe(screenshot=True, device_context=snapshot.device_context)
        except UnsupportedOperation:
            if live is not None and self.current(snapshot) is live:
                self._image_attempted = True
            return snapshot, self.current(snapshot)
        return fresh, self.current(fresh)
