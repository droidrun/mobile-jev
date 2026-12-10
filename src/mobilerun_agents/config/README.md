# config/

**Purpose:** Define agent configuration, fresh environment snapshots and packaged asset paths.

**What belongs here / what doesn't:** Configuration data and prompt resolution belong here. Provider construction, workflow execution and authentication protocols do not.

**Contents:**

- `__init__.py` — Package marker.
- `README.md` — Module overview.
- [`user_config/`](user_config/README.md) — typed agent, model profile, tool, memory, analytics, tracing and recording settings.
- [`utils/`](utils/README.md) — safe configuration error rendering.
- `loader.py` — Read `agents.yaml` in the Mobilerun config directory, or an explicit path. Saves store only non-default choices. `ConfigLoader.update(edit)` holds a file lock from load through atomic replacement and leaves the base device config alone.
- `migration.py` — One-time import of supported settings from the old shared config.
- `settings.py` — Runtime defaults, environment-backed settings and Langfuse keys stored as `SecretStr` in environment settings.
- `paths.py` — Packaged asset and caller-relative path resolution.
- `prompts.py` — Resolves templates and renders them in an immutable sandbox. Missing variables raise an error.

## Agent defaults

| Setting | Default |
|---|---|
| Model | Use `default_setup` when set. Otherwise use a straight agent with the first LLM profile; if there are no LLM profiles, use the first provider with an environment or saved key: OpenAI (`gpt-5-mini`), Anthropic (`claude-sonnet-5`), Gemini (`gemini-3.8-flash`), then OpenRouter (`openai/gpt-5-mini`). |
| Reasoning effort | Planner: high; executor: low; agent: medium. An LLM profile can override `reasoning` for supported OpenAI models. |
| Vision | On for OpenAI, Anthropic, Gemini and TypeSafe; off for other providers unless configured. Use `vision: off`, `on`, or `only` on a profile. |
| Step budget | Agent: 25 (`agent.max_steps`); planning: 40 shared by planner turns and executor actions (`agent.planning_max_steps`). |
| Timeout | 120 seconds per LLM call (`agent.decision.timeout`); no whole-run deadline unless `agent.workflow_timeout` or `execute(timeout=…)` is set. |
| Screen settling | Pause 100 ms (`agent.settle_delay: 0.1`, in seconds) before observing after an action. Set the delay to `0` to disable it. |

**Examples:**

```python
from mobilerun_agents.config.user_config import MobileConfig

config = MobileConfig()
config.agent.max_steps = 10
config.memory.token_limit = 8000
```

Profiles in `agents.yaml` store choices, not credentials. Use `agent providers add` for model provider keys. Profile base URLs cannot include userinfo, a query string, or a fragment. There is no free-form profile options field. A setup names either a selector or both a planner and executor. Only a decision model selector or executor can have a delegate. The planner and delegate always name LLM profiles.

```yaml
profiles:
  luna: {provider: openai, model: gpt-6-luna, reasoning: low}
  sol: {provider: openai, model: gpt-6.1-sol, reasoning: high}
  jev-on: {provider: typesafe, vision: on, min_confidence: 0.7}
setups:
  fast: {selector: luna}
  deep: {planner: sol, executor: jev-on, delegate: luna}
default_setup: fast
```

### Memory

Use `memory.executor.blocks` and `memory.planner.blocks` to select and order the
blocks for each role. Put block-specific settings under `options.<block_name>`:

```yaml
memory:
  token_limit: 50000
  chat_history_ratio: 0.7
  executor:
    blocks: [setup, goal, last_step, progress, history, app_cards]
    options:
      history: {steps: 5}
  planner:
    options:
      subgoal_history: {subgoals: 5}
```

`token_limit` and `chat_history_ratio` default to the values above. The ratio
must be strictly between 0 and 1. At the defaults, LlamaIndex uses about 35,000
tokens for recent LLM executor turns, leaving about 15,000 for blocks when the
history is full. For a known model context window, the effective executor
memory budget cannot exceed 75% of that window, starting with the first request.
If the adapter only has a generic fallback window, the configured budget is
used instead. The memory budget does not
include the current screen or system instructions and is not a request-size cap.

The default executor blocks are `setup`, `goal`, `last_step`, `progress`, and
`app_cards`. `progress` adds guard warnings without adding old steps. The example
opts into `history` for those older steps. If a custom list includes `history`
but omits `progress`, `history` still shows the warnings. The `steps` and
`subgoals` values shown are the block defaults. Move `memory.executor.history` and
`memory.planner.history` to the corresponding paths above. Remove the old
`memory.executor.last_step_screenshot` key: memory no longer includes prior
screenshots. If your config already uses `memory.executor.options.last_step.screenshot`,
omit it or set it to `false`. Set `vision: on` on the model profile to include
the current screen in the selector prompt instead.

### Upgrading from a shared `config.yaml`

On the first default load or edit, if `agents.yaml` is missing or empty, the add-on
imports supported agent settings from `config.yaml` in the same config directory
(or the source selected by `MOBILERUN_CONFIG`). It never changes the source. A
successful import writes `_legacy_imported: true` to `agents.yaml`; normal saves
keep that marker. An existing nonempty `agents.yaml` or a load with an explicit
agent config path is never replaced by the importer.

The import converts supported LLM profile fields and creates a default setup from
the old fast-agent profile or planning roles when available. It also brings over
supported agent and tool options and tracing settings (including
explicit Langfuse overrides, in a private file). An
explicit `logging.save_trajectory: none` disables agent recording; `step` and
`action` enable the new recording format. Compatible bundled prompt references
are updated, and existing CWD-relative overrides become absolute paths.

Use model tool names in `tools.exclude`, for example `[tap_element, tap, type,
start_app, key, list_apps]`. The importer translates legacy names with a current
counterpart. Area taps and long presses have no separate built-in model tools.
Existing `input_text` exclusions are normalized to `type` when loaded.

Review the resulting setup before running an agent. Legacy external-agent and
MCP definitions, retired agent modes, unsupported prompts and trajectory output
options, and provider credentials or custom profile `kwargs` stay in the old
file. Set provider keys with `agent providers add` and recreate any unsupported
profiles or setups with `agent profiles add` and `agent configure`. To retry an
import, move your `agents.yaml` aside first; do not delete the source file.

### Telemetry

Set `DO_NOT_TRACK=1` to disable anonymous product telemetry. Remove `analytics`
from `agents.yaml` and replace `MOBILERUN_TELEMETRY_ENABLED` with `DO_NOT_TRACK=1`
if you previously opted out. The importer does not carry over `telemetry.enabled`
from shared `config.yaml`. `DO_NOT_TRACK` does not disable opt-in tracing.

### Recording

```yaml
recording:
  enabled: true
```

Agent recording is on by default. `MOBILERUN_AGENT_RECORDING_ENABLED` overrides the YAML value; the operator's `record=` argument (or `agent run --no-record`) takes precedence over both. Stealth vetoes recording regardless of settings.

Recorded runs are saved under `<MOBILERUN_RUNS_DIR>/<run_id>/`, defaulting to `<MOBILERUN_USER_CONFIG_DIR>/runs`. `ExecutionResult.trajectory_path` locates the recording. For actions-only capture, the recorder installs hooks on the original device handle. The agent adds only `agent.json`; its prompt screenshots stay in memory. A full recorder also saves screen evidence. Set `agent.mask_screens: true` or `recording.mask_recordings: true` to opt in independently. Each replaces password and held vault values in UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Otherwise both are raw. Caller-owned recorders keep their own setting. See [masking limits](../../../README.md#secrets). Macros use `MOBILERUN_MACRO_DIRECTORY`.

**Depends on / used by:** Depends on shared base configuration and Pydantic. Relative prompt paths resolve only inside the add-on package; set a prompt field to an absolute path to override a bundled prompt. Providers, services, workflows and entry points consume these models.
