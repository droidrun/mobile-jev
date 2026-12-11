# Progress guard

**Purpose:** Evaluate the executor's stop conditions and return a terminal status
with a concrete explanation.

**What belongs here / what doesn't:** Stop policy and user-facing explanations.
This service does not access devices or models.

**Contents:**

| File | Role |
| --- | --- |
| `guard.py` | Check limits and render the matching stop message. |

**Examples:** The executor calls `check(state, config)` after observing the result
of a step. It returns `None` when the run can continue.

**Depends on / used by:** The executor workflow calls the guard. It shares progress
counts with the [memory blocks](../memory/README.md#executor).
