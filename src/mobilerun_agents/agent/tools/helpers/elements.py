"""Choice labels from sanitized screen rows; core resolves reachability on dispatch."""

from __future__ import annotations

from collections.abc import Iterable

from mobilerun.models.screen import ProjectedElement, ScreenView

from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import DecisionConfig


def _short_class(element: ProjectedElement) -> str:
    return element.class_name.rsplit(".", 1)[-1].removeprefix("XCUIElementType")


def _kind(element: ProjectedElement) -> str:
    short = _short_class(element).lower()
    if "switch" in short or short in {"toggle", "togglebutton"}:
        return "switch"
    if "checkbox" in short:
        return "checkbox"
    if "radiobutton" in short:
        return "radio_button"
    if (
        element.editable is True
        or "edittext" in short
        or short
        in {
            "textfield",
            "securetextfield",
            "searchfield",
            "searchview",
            "autocompletetextview",
        }
        or (short == "textview" and (element.legacy_ios or element.class_name.startswith("XCUI")))
    ):
        return "text_field"
    if "button" in short:
        return "button"
    return {
        "tab": "tab",
        "slider": "slider",
        "seekbar": "slider",
        "spinner": "dropdown",
        "checkedtextview": "option",
    }.get(short, "")


def _name(element: ProjectedElement) -> str:
    label = element.label.strip()
    if label in {element.resource_id, element.class_name} or label.startswith("XCUIElementType"):
        label = ""
    description = element.description.strip()
    if description.startswith("XCUIElementType"):
        description = ""
    if _kind(element) == "text_field":
        return description or element.hint or ("" if element.password else label)
    if (
        element.class_name.startswith("XCUIElementType")
        and label in {"0", "1"}
        and (
            _kind(element) in {"switch", "checkbox", "radio_button", "option"}
            or _short_class(element) == "Cell"
            or description
        )
    ):
        label = ""
    return ", ".join(
        part
        for part in (label, description if description.lower() not in label.lower() else "")
        if part
    )


def _state_note(element: ProjectedElement) -> str:
    checked = element.checked
    if checked is None and _kind(element) in {"switch", "checkbox", "radio_button", "option"}:
        value = element.value or element.label
        if value in {"0", "1"}:
            checked = value == "1"
    return "" if checked is None else "state_true" if checked else "state_false"


def _interactive(element: ProjectedElement) -> bool:
    return element.clickable is not False or element.long_clickable is True


def tap_eligible(element: ProjectedElement, input_size: tuple[int, int] | None) -> bool:
    """Accept unknown clickability, but never an explicitly non-clickable target."""
    if (
        element.bounds is None
        or element.clickable is False
        or element.enabled is False
        or element.visible is False
    ):
        return False
    left, top, right, bottom = element.bounds
    if right <= left or bottom <= top:
        return False
    if input_size is None:
        return True
    width, height = input_size
    return right > 0 and left < width and bottom > 0 and top < height


def element_targets(
    state: ScreenView, config: DecisionConfig | None = None
) -> tuple[tuple[int, str], ...]:
    config = config or DecisionConfig()
    elements = [
        row for row in state.elements if row.bounds is not None and row.visible is not False
    ]
    parents = {row.index: row.parent_index for row in elements}
    options: list[tuple[int, str]] = []
    width, height = state.geometry.input_size or (0, 0)
    screen_area = width * height
    borrowed = borrowed_names(elements, parents, screen_area, config)
    targets = [e for e in elements if tap_eligible(e, state.geometry.input_size)]
    toggles = toggle_names(targets, elements, parents, borrowed, screen_area, config)
    submit = keyboard_submit_indices(elements, parents)
    focus_index = state.focused_index
    widgets: dict[int, ProjectedElement] = {}
    for widget in elements:
        if _interactive(widget) or not _state_note(widget):
            continue
        owner = _smallest_container(
            widget,
            (c for c in elements if _interactive(c)),
            parents,
            screen_area * config.max_owner_screen_share,
        )
        if owner is not None:
            widgets.setdefault(owner.index, widget)
    seen = set()
    for e in targets:
        if e.index in seen:
            continue
        seen.add(e.index)
        assert e.bounds is not None
        _, top, _, bottom = e.bounds
        y = (max(0, top) + min(bottom, height)) / 2 if height else 0
        name = _name(e) or toggles.get(e.index, "")
        resource = e.resource_id.rsplit("/", 1)[-1]
        if not name:
            name = ", ".join(borrowed.get(e.index, []))
            if name and resource and not any(char.isalpha() for char in name):
                name = f"{resource}: {name}"
        name = name or resource
        contents = ""
        kind = _kind(e)
        if kind == "text_field":
            # Legacy iOS can provide a real label alongside a separate value and placeholder.
            legacy_label = e.label if e.legacy_ios and e.value and e.label != e.value else ""
            field_label = (
                e.description
                or legacy_label
                or e.hint
                or label_beside(e, elements, config.knob_slack)
            )
            if field_label:
                name = field_label
            if not e.password and not state.opaque:
                value = e.value or ("" if e.legacy_ios else e.label)
                if value not in {name, e.description, e.hint, e.class_name, e.resource_id}:
                    contents = value
        nested_widget = widgets.get(e.index)
        element_kind = kind or (_kind(nested_widget) if nested_widget else "")
        if _short_class(e) in {"SearchField", "SearchView"}:
            element_kind = "search_field"
        state_note = _state_note(e) or (_state_note(nested_widget) if nested_widget else "")
        notes = [state_note] if state_note else []
        extra = e.value if kind in {"slider", "dropdown"} and e.value not in {name, e.hint} else ""
        if e.index == focus_index:
            notes.append("focused")
        if e.password:
            notes.append("password")
        if height and y < height * config.edge_share:
            notes.append("top")
        elif height and y > height * (1 - config.edge_share):
            notes.append("bottom")
        options.append(
            (
                e.index,
                render_prompt(
                    config.candidate_prompt,
                    kind="element",
                    index=e.index,
                    element_kind="keyboard_key" if e.index in submit else element_kind,
                    label=name,
                    contents=contents,
                    extra=extra,
                    notes=notes,
                    unnamed_class=_short_class(e),
                ),
            )
        )
    return tuple(options)


def _ancestor(
    outer: ProjectedElement, inner: ProjectedElement, parents: dict[int, int | None]
) -> bool:
    parent = inner.parent_index
    visited = {inner.index}
    while parent is not None and parent not in visited:
        if parent == outer.index:
            return True
        visited.add(parent)
        parent = parents.get(parent)
    return False


def inside(inner: ProjectedElement, outer: ProjectedElement, slack: int = 0) -> bool:
    a, b = inner.bounds, outer.bounds
    assert a is not None and b is not None
    return (
        b[0] - slack <= a[0]
        and b[1] - slack <= a[1]
        and a[2] <= b[2] + slack
        and a[3] <= b[3] + slack
    )


def area(element: ProjectedElement) -> int:
    assert element.bounds is not None
    left, top, right, bottom = element.bounds
    return (right - left) * (bottom - top)


def _smallest_container(
    element: ProjectedElement,
    candidates: Iterable[ProjectedElement],
    parents: dict[int, int | None],
    max_area: float,
    slack: int = 0,
) -> ProjectedElement | None:
    has_hierarchy = any(parent is not None for parent in parents.values())
    containers = (
        c
        for c in candidates
        if c is not element
        and inside(element, c, slack)
        and (not has_hierarchy or _ancestor(c, element, parents))
        and (not max_area or area(c) <= max_area)
    )
    return min(containers, key=area, default=None)


def label_beside(element: ProjectedElement, elements: list[ProjectedElement], slack: int) -> str:
    assert element.bounds is not None
    y = (element.bounds[1] + element.bounds[3]) // 2
    labels = [
        other
        for other in elements
        if other is not element
        and other.bounds is not None
        and other.visible is not False
        and not _kind(other)
        and _name(other)
        and other.bounds[1] <= y <= other.bounds[3]
        and other.bounds[2] <= element.bounds[0] + slack
    ]
    nearest = max(labels, key=lambda other: other.bounds[2] if other.bounds else 0, default=None)
    return _name(nearest) if nearest else ""


def borrowed_names(
    elements: list[ProjectedElement],
    parents: dict[int, int | None],
    screen_area: int,
    config: DecisionConfig,
) -> dict[int, list[str]]:
    borrowed: dict[int, list[str]] = {}
    containers = [e for e in elements if _interactive(e)]
    for e in elements:
        if _interactive(e) or not _name(e) or _kind(e) == "text_field":
            continue
        owner = _smallest_container(
            e, containers, parents, screen_area * config.max_owner_screen_share
        )
        if owner is not None:
            texts = borrowed.setdefault(owner.index, [])
            if _name(e) not in texts and len(texts) < config.borrowed_text_limit:
                texts.append(_name(e))
    return borrowed


def toggle_names(
    targets: list[ProjectedElement],
    elements: list[ProjectedElement],
    parents: dict[int, int | None],
    borrowed: dict[int, list[str]],
    screen_area: int,
    config: DecisionConfig,
) -> dict[int, str]:
    names: dict[int, str] = {}
    for e in targets:
        if _kind(e) not in {"switch", "checkbox", "radio_button", "option"} or _name(e):
            continue
        owner = _smallest_container(
            e,
            (c for c in elements if _name(c) or borrowed.get(c.index)),
            parents,
            screen_area * config.max_owner_screen_share,
            config.knob_slack,
        )
        if owner is not None:
            names[e.index] = _name(owner) or ", ".join(borrowed.get(owner.index, []))
        else:
            names[e.index] = label_beside(e, elements, config.knob_slack)
    return names


def keyboard_submit_indices(
    elements: list[ProjectedElement], parents: dict[int, int | None]
) -> set[int]:
    verbs = {"search", "go", "done", "return", "send", "next", "join", "continue", "route"}
    return {
        e.index
        for keyboard in elements
        if _short_class(keyboard) == "Keyboard"
        for e in elements
        if _ancestor(keyboard, e, parents) and {_name(e).lower(), e.resource_id.lower()} & verbs
    }
