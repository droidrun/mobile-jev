# Rendering

**Purpose:** Render memory without storing step-local prompts.

**What belongs here / what doesn't:** Keep this code scoped to the package; orchestration remains with its callers.

**Contents:**

- `read.py` — Renders from current workflow state.
- `progress.py` — Renders guard warnings and the last action on the current screen for executor memory.
- `template.py` — Formats blocks and retains supported media.


**Examples:** See the [parent package](../README.md) for usage.

**Depends on / used by:** Used by the parent package and its consumers.
