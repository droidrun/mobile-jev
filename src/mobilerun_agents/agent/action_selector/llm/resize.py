"""Screenshot resize policy for chat model limits."""

from dataclasses import dataclass

from mobilerun.utils.images import anthropic_resized_size, fit_dimensions_to_max_side

from .models import Capabilities


@dataclass(frozen=True)
class ModelResizePolicy:
    """Apply the configured model's image limits."""

    limits: Capabilities

    def effective_dims(self, width: int, height: int) -> tuple[int, int]:
        limits = self.limits
        if limits.image_token_limit and limits.max_image_side:
            width, height = anthropic_resized_size(
                width, height, limits.max_image_side, limits.image_token_limit
            )
        for limit in (limits.max_image_side, limits.grounding_max_side):
            if limit:
                width, height = fit_dimensions_to_max_side(width, height, limit)
        return width, height
