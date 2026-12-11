"""A model-local screenshot with its coordinate geometry."""

from dataclasses import dataclass, field

from mobilerun.core.screen import ScreenSnapshot
from mobilerun.models.screen import ModelGeometry

from .models import Capabilities
from .resize import ModelResizePolicy


@dataclass(frozen=True)
class ModelImage:
    data: bytes | None = field(repr=False)
    geometry: ModelGeometry

    @classmethod
    def from_screen(cls, screen: ScreenSnapshot | None, limits: Capabilities) -> "ModelImage":
        if screen is None:
            return cls(None, ModelGeometry())
        geometry = screen.ui.geometry
        size = geometry.model_size
        normalized = geometry.input_size is not None and (
            geometry.normalized or (size is not None and limits.normalized_coords)
        )
        if size is not None:
            size = ModelResizePolicy(limits).effective_dims(*size)
        data = screen.render_screenshot(size=size, normalized=normalized)
        return cls(
            data,
            (
                ModelGeometry(
                    input_size=geometry.input_size, model_size=size, normalized=normalized
                )
                if data is not None
                else geometry
            ),
        )
