# Changelog

## Unreleased

- Remove the add-on's `sensitive_parameters` tool option. Local tool inputs and device actions use the standard recording behavior.

- Track workflow completion and abstention in `TerminalStatus`. Operators return the framework's typed `ExecutionResult` with the answer, validated output, step count, and recording path when available.
- Persist the framework's `ScreenView` in each step. Keep the native observation and model screenshots outside workflow state; use the active observation for indexed taps and coordinate grounding.
- Reuse core's `Action` for candidate and history data, `DeviceDescriptor` for device identity and backend metadata, and `InstalledApp` for app IDs and labels.
- Use the framework's `device_command` for `agent run`. `--config` selects device settings; `--agent-config` selects agent settings. Attaching to an existing cloud phone requires login but not separate consent. Core operations that require approval prompt interactively or require `--yes` in non-interactive runs. Macro recovery grants only scoped indexed-tap approval when the selected agent uses it; that grant does not allow commerce.
- Use the framework's account task client for `agent task trajectory`. Retrieval does not authorize purchases, and screenshots are downloaded only with `--out`.
- Declare Mobilerun plugin API version 1 in add-on entry-point modules.
- Give LLM executors text-only chat history for accepted selections. The default memory budget is now 50,000 tokens, with 70% for chat history and a lower effective budget for models with smaller context windows. Keep `last_step` for action feedback; the older `history` block is opt-in.
- Record vault references in schema-3 agent recordings and macros. Re-record older macros before replay. Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password and held vault values in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting.
- Send usage events, including raw task goals, through the framework's telemetry module. Use `DO_NOT_TRACK=1` instead of `analytics.enabled` or `MOBILERUN_TELEMETRY_ENABLED`. OpenTelemetry tracing remains opt-in and separate.
- Restore executor warnings about repeated actions, unchanged screens, and screen revisits without re-enabling older action history. Report the specific reason when a progress guard stops the run. Custom `memory.executor.blocks` lists must include `progress` (or `history`) to get these warnings.
