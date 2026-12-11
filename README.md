# Mobilerun Agents

Run model-guided tasks and guarded macro replay on Mobilerun devices.

## Quick start

```sh
mobilerun agent providers add openai
mobilerun agent profiles add luna --provider openai --model gpt-6-luna
mobilerun agent configure fast --selector luna
mobilerun agent run "Open Settings and read the Android version" DEVICE --setup fast
```

Set the provider API key in the environment or save it with `agent providers add`. Profiles name reusable models, including Jev (TypeSafe). Setups choose a selector or a planner and executor, with optional LLM delegation for Jev. See the [agent CLI guide](src/mobilerun_agents/cli/agent/README.md). Agent runs may send screen contents to a model and incur provider charges. Attaching to an existing cloud phone requires a cloud login, but does not prompt for approval by itself. If an operation requires approval (for example, resuming a cloud phone), the CLI prompts in a terminal and otherwise requires `--yes`. Use `--agent-config` for agent settings and `--config` for device settings.

## Operators

This version pairs with `mobilerun==1.0.0`, `mobilerun-core==2.0.0`, and `mobilerun-sdk==6.4.0`. Pass a core `AsyncDevice` to each operator call. The caller owns the device and any supplied extensions.

```python
from mobilerun_agents import AgentOperator, MacroAgentOperator, PlanningOperator
from mobilerun_core import AsyncMobilerun

async with AsyncMobilerun() as run:
    device = await run.connect("emulator-5554", backend="local-android-adb")
    result = await AgentOperator().do(device, "Read the battery level")

    # Requires a default planning setup.
    result = await PlanningOperator().do(device, "Find and report the app version")

    # Replay a schema-3 macro, handing off on an eligible screen mismatch.
    result = await MacroAgentOperator("macros/my-task/v1.jsonl").do(device, "Finish the task")
```

Pass standalone framework extensions with `AgentOperator(extensions=[service])`; expose their tools with `@function`. Supply the handle explicitly to extensions that need it, for example `DictCredentials(values, device=device)`. Model-assisted macro repair does not run extension tools. Re-record macros made with the old schema.

### External operators

To plug in your own operator, register it in your package's `pyproject.toml`:

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_package.plugin:InventoryOperator"
```

Export a concrete `mobilerun.core.operator.Operator` subclass constructible with `extensions=` alone. After installing the package, call `await ExternalOperator("inventory", extensions=[service]).do(device, "Count items")` (import `ExternalOperator` from `mobilerun_agents`). It loads and constructs the plug-in once per wrapper and forwards the device, output type, step budget, and timeout. This package registers `agent` and `planning` in this group; `agent_macro` belongs only to `mobilerun.macro_handoff`.

To add context without replacing the operator, [write a memory block](src/mobilerun_agents/agent/memory/README.md#write-your-own-block). Register its factory in `mobilerun.memory_blocks`, or pass it to an operator's `memory_blocks` mapping, then enable it by name in `agents.yaml`.

To run your own agent implementation, [connect an operator plugin](src/mobilerun_agents/agent/operators/README.md#connect-your-operator-to-the-agent-cli).

## Defaults

| Setting | Default |
|---|---|
| Agent step budget | 25 (`agent.max_steps`) |
| Planning total budget | 40 steps shared by planner turns and executor actions (`agent.planning_max_steps`) |
| Planning subgoal budget | 10 (`agent.planning.subgoal_steps`) |
| Memory token budget | 50,000 (`memory.token_limit`), with 70% for LLM executor chat history (`memory.chat_history_ratio`) |
| Progress guards | Stop after 5 identical calls on the same target, 5 unchanged-screen steps, or 4 visits to the same screen. The default `progress` memory block warns before these limits. |
| Vision | Profile/provider-dependent; override with `--vision off|on|only` |
| Screen settling | Pause 100 ms before observing after an action (`agent.settle_delay: 0.1`, in seconds; `0` disables it) |

## Saved data and diagnostics

The agent observes, selects, acts, and finishes. A planning run shares the same device, screen, and recorder with each child, but creates fresh executor memory for each subgoal. LLM executors remember recent text turns and the latest action result. Vision-enabled models can see the current live screen; model images are not stored in chat history or workflow state, or exported to traces. Full screen recording is a separate, explicit choice.

Each planner turn and executor action costs one step. Override the total with `PlanningOperator().do(device, goal, max_steps=...)`. If the planner takes the last step, it must call `complete` and report what blocked it if the goal is unfinished.

By default the agent uses framework action hooks without wrapping the core device. Set `record=False`, use `--no-record`, set `recording.enabled: false`, or set `MOBILERUN_AGENT_RECORDING_ENABLED=false` to opt out. An enclosing recording veto also applies. To borrow a recorder, enter it on the same device and pass it with `recorder=`. The caller still owns its lifetime.

| Recording | What the framework saves |
|---|---|
| `ActionRecording` (default) | Actions, replayable arguments, outcome and timing. Vault input uses references; other typed input may be recorded. No extra observations for recording. |
| `ScreenRecording` or `full_evidence=True` | Action evidence plus before/after fingerprints, screen data and screenshots when available. Masking has limits; see Secrets below. |
| Recording veto or opt-out | No recording for the run, including with a borrowed recorder. |

The framework writes `run.json`, `steps.jsonl`, and, for full recording, `screens/` under `<MOBILERUN_RUNS_DIR>/<run_id>/`. The agent adds `agent.json` with reasoning linked to step IDs; when recording masking is enabled, it omits free-form reasoning, plans and memory that could repeat raw screens. Published macros use `<MOBILERUN_MACRO_DIRECTORY>/<name>/vN.jsonl`. Actions-only macros replay without screen guards; repair needs a recorded after fingerprint. Treat run records, screenshots and macros as private device data.

Use `mobilerun --debug agent run …` for selector choices, model-call diagnostics, run details and tracebacks. Treat run data, screenshots and macros as private device data.

### Telemetry

Product telemetry sends `run_started` (including the raw task goal and settings), `app_visited`, and `run_finished` via `mobilerun.telemetry`. Set `DO_NOT_TRACK=1` to opt out. This does not control opt-in OpenTelemetry tracing.

### Secrets

Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password and held vault values in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. Pass credential providers as extensions. Matching is exact-string based: transformed or partial values may remain visible. A cloud vault supplies only values fetched in its session.

When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. Treat screen data and recordings as sensitive.

See [demo instructions](tests/demo/README.md), [contributing](CONTRIBUTING.md), and [MIT license](LICENSE).
Plugin entry-point modules declare `PLUGIN_API_VERSION = 1` for Mobilerun's loader.
