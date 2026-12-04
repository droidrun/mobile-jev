# Blocks

**Purpose:** Construct built-ins and collect tools from configured blocks.

**What belongs here / what doesn't:** Keep this code scoped to the package; orchestration remains with its callers.

**Contents:**

- `builtin.py` — Built-in block factories.
- `interfaces.py` — Contract for blocks contributing tools.
- `tools.py` — Collect model-callable tools.


**Examples:** See the [parent package](../README.md) for usage.

**Depends on / used by:** Used by the parent package and its consumers.
