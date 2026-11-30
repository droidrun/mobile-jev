"""Convert compact, legacy-shaped test literals into typed prompt rows."""

from mobilerun.models.screen import ModelGeometry, ProjectedElement, ScreenView


def projected_element(row, *, parent_index=None):
    details = row.get("details", {})
    checked = row.get("checkedState")
    return ProjectedElement(
        index=row.get("index", 1),
        class_name=row.get("className") or row.get("type", ""),
        label=row.get("text") or row.get("label", ""),
        bounds=tuple(map(int, row["bounds"].split(","))) if row.get("bounds") else None,
        resource_id=row.get("resourceId", ""),
        description=row.get("contentDescription") or details.get("description", ""),
        hint=row.get("placeholder") or details.get("hint", ""),
        value=row.get("value") or details.get("stateDescription", ""),
        enabled=row.get("isEnabled"),
        visible=row.get("isVisibleToUser"),
        clickable=row.get("isClickable"),
        long_clickable=row.get("isLongClickable"),
        editable=row.get("isEditable", details.get("editable")),
        password=row.get("password", details.get("password")),
        checked=(checked == "isChecked=True") if checked else None,
        parent_index=parent_index,
        legacy_ios=bool(row.get("type")),
    )


def screen_view(*, elements=(), input_size=None, **kwargs):
    rows = []
    ancestors = []
    for row in elements:
        if isinstance(row, ProjectedElement):
            rows.append(row)
            continue
        index = row.get("index", 1)
        while ancestors and index > ancestors[-1][1]:
            ancestors.pop()
        rows.append(projected_element(row, parent_index=ancestors[-1][0] if ancestors else None))
        if descendants := row.get("descendants"):
            ancestors.append((index, index + descendants))
    return ScreenView(elements=tuple(rows), geometry=ModelGeometry(input_size=input_size), **kwargs)
