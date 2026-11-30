# Step snapshots

**Purpose:** Keep the model-facing observation in workflow state without storing live screenshots or native references.

**What belongs here / what doesn't:** Persist `ScreenView` with step metadata; keep the live observation in the run-local screen owner.

**Contents:**

- `__init__.py` — snapshot package exports.
- `screen.py` — `StepScreen`, the run-local owner of live observations.
- `step.py` — `StepSnapshot`, the workflow record and screen comparison.

**Examples:** `snapshot = await step_screen.observe()` captures a step; `snapshot.ui.geometry` maps model coordinates to device input.

**Depends on / used by:** Uses the framework screen provider; workflows and selectors use it to share evidence from one observation.
