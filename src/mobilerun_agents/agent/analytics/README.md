# Run analytics and tracing

**Purpose:** Record allowlisted run metrics and optional LLM traces without making them part of the action loop.

**What belongs here / what doesn't:** Collect observations and final counts here. Device commands and local diagnostic artifacts belong elsewhere.

**Contents:**

- `__init__.py` — package entry.
- `consumer.py` — `RunAnalytics` and product events.
- `tracing.py` — scopes OpenInference tracing to one run.
- [`traces/`](traces/README.md) — pipeline construction, sampling and span privacy.

**Examples:** `analytics = RunAnalytics(run_id, goal=goal, planner_llm=planner_llm, selector_llm=selector_llm, tools=tools, max_steps=max_steps, timeout=timeout, planner_vision=planner_vision, selector_vision=selector_vision, planning=planning, config=config)`; `analytics.on_observe(package, activity, step)` tracks package and activity changes when enabled. End the run with `await analytics.finish(success, steps)`.

**Events:** `run_started` sends the raw goal text, model and vision roles, offered tool names, step limit, timeout, planning mode, tracing state and custom-prompt indicators. `app_visited` sends package, activity and step; `run_finished` sends success, step and unique-visit counts, but not the completion reason. Each includes the run ID.

**Depends on / used by:** Delegates to `mobilerun.telemetry`. Set `DO_NOT_TRACK=1` to opt out, including sending the goal text.
