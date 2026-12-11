# Operators

## Connect your operator to the agent CLI

Install a distribution registering a concrete framework `Operator` subclass:

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_agent.operator:InventoryOperator"
```

The entry module must declare `PLUGIN_API_VERSION = 1`. The class must accept
`extensions=` without other required arguments and implement `_execute`;
`do()` handles preflight. Then run:

```bash
mobilerun plugins list
mobilerun agent run --operator inventory "Open inventory"
```

The CLI loads the selected class and constructs it with `extensions=()`.
`--operator` cannot be combined with `--setup`, `--vision`, `--mask`,
`--mask-recording`, or `--full-evidence`; the plugin owns those behaviors.
Configured `agent.mask_screens` or `recording.mask_recordings` also conflicts
with `--operator`, because plugin masking cannot be verified.
Python callers can use `ExternalOperator("inventory", extensions=[extension])`
from `mobilerun_agents.agent.operators` and call `do(device, goal)`. It loads
the plugin lazily and delegates to one instance. Plugin code can use models
or incur costs; inspect and trust it before running.

**Purpose:** Execute a device instruction through a built-in workflow or an installed operator.

**What belongs here / what doesn't:** Built-in operators load configuration and consume events; workflow steps and tool dispatch stay in `workflows/`. External operators own their execution and don't use the built-in consumers.

The workflow streams live data; the operator writes only `agent.json` into the recorded run. It stores sanitized thoughts, plans, memory, and tool choices linked to committed action IDs in the core `steps.jsonl`. Workflow contexts and prompt screenshots are not saved by the agent. If a successful workflow's output does not match the requested schema, `ExecutionResult.output` is `None`.

Direct and planning operators borrow the caller's `AsyncDevice` and explicit `extensions=`. Use `do()` for instructions and `expect()` for typed verification. Framework tools are compiled once per run; add-on `@tool` declarations still go in `tools=`. The caller keeps ownership of the device and extensions.

An extension instance cannot be recorded by two concurrent runs. Use a separate instance per concurrent run, or use `record=False`.

`record=` overrides `MOBILERUN_AGENT_RECORDING_ENABLED`, then `agents.yaml` (`recording.enabled`, default `true`). An enclosing recording veto takes priority. The default `ActionRecording` installs device hooks without taking extra screenshots. `full_evidence=True` also saves before/after screen evidence. Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password and held vault values in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. To reuse hooks, pass an already-entered recorder for the same device with `recorder=` at construction or on a single `do()` call. Construct it with the same extension instances as the operator so extension calls are recorded and held values can be masked when enabled. The caller owns a borrowed recorder; the operator does not finalize or detach it or export a macro from it. For a run it creates, the operator publishes a versioned macro only after successful completion with replayable actions.

When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. See [Secrets](../../../../README.md#secrets).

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
