# Operators

**Purpose:** Execute a device instruction through a built-in workflow or an installed operator.

**What belongs here / what doesn't:** Built-in operators load configuration and consume events; workflow steps and tool dispatch stay in `workflows/`. External operators own their execution and don't use the built-in consumers.

The workflow streams live data; the operator writes only `agent.json` into the recorded run. It stores sanitized thoughts, plans, memory, and tool choices linked to committed action IDs in the core `steps.jsonl`. Workflow contexts and prompt screenshots are not saved by the agent. If a successful workflow's output does not match the requested schema, `ExecutionResult.output` is `None`.

Direct and planning operators borrow the caller's `AsyncDevice` and explicit `extensions=`. Use `do()` for instructions and `expect()` for typed verification. Framework tools are compiled once per run; add-on `@tool` declarations still go in `tools=`. The caller keeps ownership of the device and extensions.

`record=` overrides `MOBILERUN_AGENT_RECORDING_ENABLED`, then `agents.yaml` (`recording.enabled`, default `true`). An enclosing recording veto takes priority. The default `ActionRecording` installs device hooks without taking extra screenshots. `full_evidence=True` also saves before/after screen evidence, including unredacted PNGs. To reuse hooks, pass an already-entered recorder for the same device with `recorder=` at construction or on a single `do()` call. A borrowed recorder shares its run's redactor; `do(..., redactor=...)` can also share privacy state without passing a recorder. The operator does not finalize or detach a borrowed recorder or export a macro from it. For a run it creates, the operator publishes a versioned macro only after successful completion with replayable actions.

**Contents:**
- `__init__.py` — public operator exports.
- `agent.py` — `AgentOperator` for direct action selection.
- `planning.py` — `PlanningOperator` starts `PlanningWorkflow` with a planner and executor, or uses the default planning setup when either is not supplied.
- `external.py` — `ExternalOperator` lazily loads one named `mobilerun.operators` entry point exporting a concrete base `Operator` subclass constructible with `extensions=` alone. It forwards `do()` to the same plugin instance, which validates the device pairing and returns its result unchanged.
- `consumers.py` — builds per-run resources, consumes one event stream, and maps the workflow result to `ExecutionResult`.
- `recording.py` — resolves opt-in policy and recorder ownership.
- `evidence.py` — writes sanitized entries to `agent.json` atomically.

**Examples:**

Use the configured planner and executor to split a goal into steps. This can use LLM tokens.

```python
from mobilerun_agents import PlanningOperator

result = await PlanningOperator().do(device, "Count unread messages", max_steps=20)
```

**Depends on / used by:** Built on the base `Operator` contract and agent workflows; used by Python callers, macro recovery and the CLI.
