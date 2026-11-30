# Traces

**Purpose:** Build, scope and sanitize tracing pipelines.

**What belongs here / what doesn't:** Keep this code scoped to the package; orchestration remains with its callers.

**Contents:**

- `pipeline.py` — Provider selection, construction and flushing.
- `processor.py` — Sanitizes completed spans.
- `run.py` — Run outcome attributes.
- `sampler.py` — Samples only opted-in tasks.
- `state.py` — Task-local sampling and redaction state.


**Examples:** See the [parent package](../README.md) for usage.

**Depends on / used by:** Used by the parent package and its consumers.
