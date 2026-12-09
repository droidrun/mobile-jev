# Agent contract models

**Purpose:** Share selector and planner contracts without using LlamaIndex types.

**What belongs here / what doesn't:** Records and interfaces only; not workflow steps, provider conversion or storage.

**Contents:**

| File | Models |
| --- | --- |
| `__init__.py` | Package marker. |
| `turn.py` | Turn state and read-only prompt memory interfaces; text and optional prompt media. |
| `selection.py` | Selected calls, selector results, and text-only chat turns awaiting validation. |
| `plan.py` | Subgoal plans and final outcomes. |

**Examples:** `SelectedCall(tool_id="call-1", tool_name="wait", tool_kwargs={})` requests a tool without executing it.

**Depends on / used by:** [Selectors](../action_selector/README.md), [planners](../planner/README.md), and workflows use these records. The turn context can emit an agent detail event.
