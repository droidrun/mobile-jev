# Contributing

Use Python 3.11–3.13. Add-on code belongs in `src/mobilerun_agents/`; keep the framework and core checkouts read-only. An editable development environment is useful for quick checks, but does not verify the installed distribution.

## Development checks

```sh
.venv/bin/python -m pytest
.venv/bin/python -m mypy src
.venv/bin/python -m black --check --diff src tests scripts
.venv/bin/python -m ruff check src tests scripts
git diff --check

uv lock --check
uv build
uv build --wheel --out-dir .build/sdist-wheel dist/mobilerun_agents-0.1.0.tar.gz
uv venv --python 3.13 .build/wheel-env
uv pip install --python .build/wheel-env/bin/python 'dist/mobilerun_agents-0.1.0-py3-none-any.whl[dev,langfuse]'
.build/wheel-env/bin/python scripts/check_base_api.py
.build/wheel-env/bin/python -m pytest
```

For unpublished dependency versions, build the matching framework and core wheels and pass both wheel paths to the same `uv pip install` command. Do not replace your editable environment or inject sources into wheel verification. A published dependency compatibility failure is a release blocker.

## Tests and safety

Tests use fakes and isolated configuration. Never commit secrets or call providers, cloud services or real devices in CI. Smoke tests are opt-in; inspect `tests/smoke/README.md` and get consent before live or paid runs. Clean up resources and report costs. Add fake tests for behavior changes.

Use standard logging. Omit credentials and other sensitive values at the source. Never log them in custom tools. Treat full screen recordings as private device data.

## Layout and import direction

Imports go down: CLI/public exports → `macro_agent/` → `agent/operators/` → `agent/workflows/` → services (including `agent/planner/` and `agent/tools/`) → `agent/events.py` → `agent/workflows/core/` → `agent/auth/` → `config/` and `errors/`. Within `agent/tools/`, imports go from registry to atomic to helpers; selectors may use helpers. Replay may call the agent, never the reverse. Base owns device operations, extensions and macro playback.

## Adding a selector

LLM adapters live in `agent/action_selector/llm/`; decision selectors use `DecisionModel` and `DecisionSelector`. Keep model-facing text in `assets/prompts/` and tunables in typed configuration. Use explicit types and canonical import paths; do not add compatibility aliases or shims. Jev's registry choices are finite, while selectors choose their own `vision` mode and exclusions.
