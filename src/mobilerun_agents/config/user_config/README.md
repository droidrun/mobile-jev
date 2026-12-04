# User Config

**Purpose:** Define the typed YAML sections for agents, profiles, and runtime services.

**What belongs here / what doesn't:** YAML schemas and validation rules belong here. File loading, migration and provider construction do not.

**Contents:**

- `__init__.py` — typed configuration imports.
- `agent.py` — agent, planning and decision defaults.
- `decision_profile.py` — decision-model profile.
- `llm_profile.py` — language-model profile and base URL validation.
- `memory.py` — role-specific blocks and token budgets.
- `mobile.py` — root YAML model and cross-section validation.
- `profile.py` — shared provider and credential policy.
- `section.py` — common Pydantic settings policy.
- `services.py` — recording, telemetry and tracing options.
- `setup.py` — planner and selector profile references.
- `tools.py` — tool availability and gesture options.
- `types.py` — shared literals and constraints.


**Examples:** `MobileConfig.model_validate(data)` validates an in-memory configuration.

**Depends on / used by:** Used by the [configuration loader](../README.md) and by agent components that consume individual sections.
