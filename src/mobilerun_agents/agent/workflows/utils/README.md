# Workflow utilities

**Purpose:** Support workflow steps without adding orchestration.

**What belongs here / what doesn't:** Helpers used by workflow steps belong here; persisted state belongs in `core/`.

**Contents:** [`verification/`](verification/README.md) adds private feedback to one selector call.

**Examples:** The agent wraps memory for the next selection after a trusted verification read.

**Depends on / used by:** Used by the agent workflow.
