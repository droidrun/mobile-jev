# Targets

**Purpose:** Resolve a tool call’s target against its observed UI.

**What belongs here / what doesn't:** Keep this code scoped to the package; orchestration remains with its callers.

**Contents:**

- `action.py` — Canonical action target and resolution.
- `elements.py` — Hit-test and label projected elements.
- `labels.py` — Render an action record’s target.


**Examples:** See the [parent package](../README.md) for usage.

**Depends on / used by:** Used by the parent package and its consumers.
