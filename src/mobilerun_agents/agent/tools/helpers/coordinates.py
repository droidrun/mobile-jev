"""Validate device-input pixels against the pinned observation."""

from collections.abc import Collection

from mobilerun.models.screen import ModelGeometry

from mobilerun_agents.config.prompts import render_prompt


class CoordinateError(ValueError):
    """A point was rejected by the local, deterministic bounds check."""


def coordinate_pairs(fields: Collection[str]) -> tuple[tuple[str, str], ...]:
    if {"x1", "y1", "x2", "y2"} <= set(fields):
        return (("x1", "y1"), ("x2", "y2"))
    if {"x", "y"} <= set(fields):
        return (("x", "y"),)
    return ()


def check_point(x: int, y: int, geometry: ModelGeometry) -> tuple[int, int]:
    size = geometry.input_size
    if size is None:
        raise CoordinateError(
            render_prompt("assets/prompts/tools/coordinate_error.jinja2", kind="inactive")
        )
    width, height = size
    if not (0 <= x < width and 0 <= y < height):
        raise CoordinateError(
            render_prompt(
                "assets/prompts/tools/coordinate_error.jinja2",
                kind="model_bounds",
                x=x,
                y=y,
                width=width,
                height=height,
            )
        )
    return x, y
