# Running an agent

**Purpose:** Combine device actions and run-local tools for one instruction, run a workflow and return an `ExecutionResult`.

**What belongs here / what doesn't:** The operator creates run resources and owns the stream consumers. The workflow, not the operator, decides when to observe or act.

**Contents:**

- `__init__.py` — package marker; import the public API from `mobilerun_agents`.
- `approval.py` — checks whether the selector configuration offers indexed taps and scopes consent to one active run on the selected device handle.
- `events.py` — shared raw events written by workflows and selectors and consumed at the output boundary.
- `operators/` — agent and external plugin operators.
- `workflows/` — observation, action and completion steps.
- `action_selector/`, `tools/` — choose an action and dispatch it through the run registry.
- `planner/` — the `Planner` contract and `LlamaIndexPlanner` implementation.
- `memory/` — live prompt context.
- `progress/` — executor stop policy and messages.
- `analytics/`, `logs/`, `auth/` — telemetry, console output and API keys.

**Examples:**

Run one instruction on a caller-owned `mobilerun_core.AsyncDevice`. This can use LLM tokens.

```python
from mobilerun_agents import AgentOperator

result = await AgentOperator().do(device, "Read the battery level", max_steps=10)
```

Pass extension instances explicitly with `AgentOperator(extensions=[vault])`.

The agent only writes `agent.json` alongside an active recording; prompt screenshots stay in memory. Actions-only recording installs hooks on the same device. Use `full_evidence=True` for before/after evidence, or pass an already-entered recorder for the same device. Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password and held vault values in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. See [recording options](../../../README.md#saved-data-and-diagnostics).

**Depends on / used by:** The operator composes workflows and services atop the core device. Python callers, CLI and macro recovery use it.
