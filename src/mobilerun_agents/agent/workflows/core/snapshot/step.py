from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

from mobilerun.core.screen import ScreenSnapshot
from mobilerun.models.context import ContextItem
from mobilerun.models.recording import Fingerprint
from mobilerun.models.screen import ScreenView
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr


class StepSnapshot(BaseModel):
    """Persisted model-facing evidence, without any native handles or pixels."""

    model_config = ConfigDict(extra="forbid")
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ui: ScreenView = Field(repr=False)
    device_context: list[ContextItem] = Field(default_factory=list, repr=False)
    fingerprint: Fingerprint | None = Field(default=None, repr=False)
    screen_projection: bool = Field(default=False, repr=False)
    _binding: UUID | None = PrivateAttr(default=None)

    @classmethod
    def from_screen(
        cls, screen: ScreenSnapshot, *, device_context: Sequence[ContextItem] = ()
    ) -> StepSnapshot:
        return cls(
            at=screen.at,
            ui=screen.ui,
            device_context=[] if screen.ui.opaque else list(device_context),
            fingerprint=screen.fingerprint,
            screen_projection=True,
        )

    def compare(self, other: StepSnapshot) -> bool | None:
        """Compare screen content, not its screenshot-dependent presentation."""
        if self.screen_projection and other.screen_projection:
            before_ui, after_ui = self.ui, other.ui
            changed = before_ui.opaque != after_ui.opaque or (
                not before_ui.opaque
                and (
                    before_ui.focused_text,
                    before_ui.focused_index,
                    before_ui.phone_state,
                    before_ui.elements,
                )
                != (
                    after_ui.focused_text,
                    after_ui.focused_index,
                    after_ui.phone_state,
                    after_ui.elements,
                )
            )
        else:
            # Direct text-only snapshots do not have screen projection data.
            changed = (self.ui.formatted_text, self.ui.focused_text) != (
                other.ui.formatted_text,
                other.ui.focused_text,
            )
        if changed:
            return True
        before, after = self.fingerprint, other.fingerprint
        return before != after if before is not None and after is not None else None
