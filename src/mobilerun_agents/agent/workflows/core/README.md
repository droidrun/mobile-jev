# Shared run contracts

**Purpose:** Represent live workflow state and the final typed result.

**What belongs here / what doesn't:** Keep plain state models here. Live device handles, clients and step orchestration belong higher up.

**Contents:**

- `__init__.py` — package entry.
- `privacy.py` — apply core secret masking to an individual workflow value.
- [`snapshot/`](snapshot/README.md) — stores the sanitized `ScreenView` in a `StepSnapshot` and keeps live screen evidence in the run-local `StepScreen`. Step comparison checks screen content before falling back to structural fingerprints and returns `None` when there is no content change and either fingerprint is unavailable.
- `state.py` — live `AgentState` and `PlanningState`, plus `ActionRecord`, `TerminalStatus`, `Outcome` and `SubgoalResult`. `ActionRecord` stores the masked core `Action`, the pre-action projection, selection thoughts and `screen_changed` for memory and guards. It is not used for macro export.
- [`utils/targets/`](utils/targets/README.md) — resolves and describes action targets against their pre-action UI. Labels omit editable values.
- [`utils/progress/`](utils/progress/README.md) — counts repeated targets, unchanged steps and revisited screens for guards and the progress and history warnings. Repetition uses class, resource ID, label and native bounds or a 48-pixel coordinate cell, not transient indices or fingerprints.

**Examples:** `from mobilerun_agents.agent.workflows.core.state import AgentState`; `state = AgentState(goal="Read the battery level")` starts with an empty action history.

**Depends on / used by:** Uses Pydantic and base JSON types. Workflows, run consumers and memory can share these contracts without importing workflow implementations.
