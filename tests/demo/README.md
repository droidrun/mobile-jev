# Run a device demo

These examples can change the phone's screen and send screen contents to model providers. Use a test device with no private data; cloud time and model calls may cost money. For offline verification, run `python -m pytest tests/demo` instead.

1. Install the agents package and base device dependencies. Configure provider credentials with environment variables or `mobilerun agent providers add PROVIDER`. Jev uses the `typesafe` provider.
2. In [`demo.py`](demo.py), set `DEVICE` to an existing cloud ID (`CLOUD = True`), or an Android serial or remote URL (`CLOUD = False`). Choose one or more names in `RUN`. `['all']` includes the comparisons and replay; it is not a smoke test.
3. Run `python tests/demo/demo.py` from the repo root. `DEBUG` shows CLI per-step detail. `MAX_STEPS` and `TIMEOUT` apply to each operator run. In planning runs, each planner turn and executor action uses one step from `MAX_STEPS`. `RESET` stops the foreground app when supported and presses Home before each run; disable it to keep the current screen.

| `RUN` name | Example |
| --- | --- |
| `llm` | Use a plain LLM with the UI tree, without screenshots. |
| `llm_vision` | Run the same goal with tree + screenshot, then screenshot only. |
| `jev` | Run Jev alone; choosing Unfinished or scoring below `JEV_MIN_CONFIDENCE` ends the run unfinished without a retry. |
| `jev_exclude` | Remove `press_button` from Jev's choices. |
| `delegation` | Hand a step to the LLM only when Jev explicitly chooses `delegate`. |
| `planner_llm` | Use an LLM planner with a separate LLM executor. |
| `planner_jev` | Use Jev alone to execute subgoals. When Jev cannot take a next action, it hands the unfinished subgoal back to the planner. |
| `planner_delegation` | Use the delegating executor on the harder `GOAL`. |
| `vault_login` | Bind the local fake or an existing cloud vault and type a password reference into Chrome. |
| `phone_number` | Temporarily bind an existing, unbound cloud number to a telephony-enabled cloud phone and read inbound SMS. Set `PHONE_NUMBER_ID`; the demo disables `sms.send`. |
| `mailbox` | Bind an existing cloud mailbox (`MAILBOX_ID`) and wait for a verification email. Send the fixture during the wait; the base API searches for new mail by default. |
| `structured` | Validate battery level and charging status with a Pydantic model. |
| `custom_tool` | Register `note`, whose workflow context is injected by type. |
| `macro` | Replay a versioned JSONL macro built from recorded steps using base `MacroPlayer`. |
| `inspect_run` | Inspect the latest run's `run.json` and `steps.jsonl` for action targets and outcomes. |
| `compare_models` | Run `COMPARE_GOAL` once per provider in `COMPARE`. |
| `compare_setups` | Run `COMPARE_GOAL` with LLM, Jev, delegation, and planner + delegation. |

The vault example requires the backend to report an editable focused field after Chrome's address bar is tapped. If the phone reports the keyboard instead, base can reject the action. Use fake credentials and **synthetic SMS/email only**. The SMS and mailbox demos report only whether a code was found and the step count, even with `DEBUG` enabled. Extension setup does not buy resources. See [`demo_extension.py`](demo_extension.py) for standalone extension wiring.

Agents record by default unless stealth or recording opt-out is active (`record=False`, `--no-record`, `recording.enabled: false`, or `MOBILERUN_AGENT_RECORDING_ENABLED=false`). Core writes `runs/<id>/run.json` and `steps.jsonl`; the agent adds only `agent.json`. A device recorder with full capture writes the before/after PNGs. Core run storage defaults to `runs` under the Mobilerun user config directory, configurable with `MOBILERUN_RUNS_DIR`. Versioned macros are stored under the Mobilerun `macros` directory. Replay requires the recording's starting screen; set `RESET = False` and prepare that screen yourself if Home is not the right starting point. Macros don't recreate temporary extension bindings; use a prior plain device-action run for replay.

## Easy agent-to-macro demo

[`ebay_macro_demo.py`](ebay_macro_demo.py) lets an agent check the first eBay result for "nintendo switch", turns the recorded run into a macro, resets the phone, and replays the macro without the model. Run `python tests/demo/ebay_macro_demo.py [DEVICE]`; it needs the eBay app and provider credentials for `PROVIDER`, and uses model tokens for the agent part only.
