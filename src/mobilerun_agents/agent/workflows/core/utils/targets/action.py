from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from mobilerun.models.screen import ProjectedElement, ScreenView

from .elements import element_at, element_label

_COORDINATE_GRID = 48


@dataclass(frozen=True)
class ActionTarget:
    index: int | None = None
    point: tuple[int, int] | None = None
    node: ProjectedElement | None = None
    focused: bool = False

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"index"} if self.index is not None else {"x", "y"})

    def label(self, limit: int | None = 60) -> str:
        if self.node is not None:
            return element_label(self.node, limit, focused=self.focused)
        return str(self.point)

    def identity(self) -> tuple[object, ...]:
        if self.node is not None:
            return (
                self.node.class_name,
                self.node.resource_id,
                self.label(limit=None),
                self.node.bounds,
            )
        assert self.point is not None
        return tuple(n // _COORDINATE_GRID for n in self.point)

    @classmethod
    def resolve(
        cls, name: str, args: Mapping[str, object], ui: ScreenView | None
    ) -> ActionTarget | None:
        index = args.get("index")
        if type(index) is int and ui is not None and (node := ui.element(index)) is not None:
            return cls(index=index, node=node, focused=ui.focused_index == node.index)
        if name.rsplit(".", 1)[-1] in {"tap", "long_press", "long_press_at"}:

            def rounded(value: object) -> int | None:
                if type(value) is int:
                    return value
                return round(value) if type(value) is float and isfinite(value) else None

            x, y = (rounded(args.get(key)) for key in ("x", "y"))
            if x is not None and y is not None:
                point = (x, y)
                if ui is not None and (node := element_at(ui, point)) is not None:
                    return cls(point=point, node=node, focused=ui.focused_index == node.index)
                return cls(point=point)
        return None
