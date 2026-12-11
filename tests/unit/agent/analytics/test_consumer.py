from threading import get_ident

import pytest
from mobilerun import telemetry

from mobilerun_agents.config.user_config import MobileConfig


@pytest.mark.anyio
async def test_visit_and_finish_events_keep_run_id_and_flush_off_loop(monkeypatch):
    from mobilerun_agents.agent.analytics.consumer import RunAnalytics

    events = []
    flushes = []
    loop_thread = get_ident()
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: flushes.append((timeout, get_ident())))
    monkeypatch.setenv("MOBILERUN_FINALIZE_TELEMETRY_SECONDS", "1.25")
    properties = {
        "goal": "Find settings",
        "llms": {
            "manager": "None",
            "executor": "None",
            "fast_agent": "FakeLLM",
            "app_opener": "None",
        },
        "tools": "tap,wait",
        "max_steps": 10,
        "timeout": 30.0,
        "vision": {"manager": False, "executor": False, "fast_agent": True},
        "reasoning": False,
        "enable_tracing": True,
        "custom_prompts": {"system_prompt": "custom"},
    }
    analytics = RunAnalytics(
        "fixture-run",
        goal="Find settings",
        planner_llm="None",
        selector_llm="FakeLLM",
        tools=["wait", "tap"],
        max_steps=10,
        timeout=30.0,
        planner_vision=False,
        selector_vision=True,
        planning=False,
        config=MobileConfig(agent={"system_prompt": "custom"}, tracing={"enabled": True}),
    )
    for step, activity in enumerate(["Home", "Home", "Settings", "Home"], 1):
        analytics.on_observe("app", activity, step)
    await analytics.finish(True, 4)
    await analytics.finish(False, 99)
    assert events == [
        ("run_started", {"run_id": "fixture-run", **properties}),
        *[
            (
                "app_visited",
                {
                    "run_id": "fixture-run",
                    "package_name": "app",
                    "activity_name": activity,
                    "step_number": step,
                },
            )
            for step, activity in [(1, "Home"), (3, "Settings"), (4, "Home")]
        ],
        (
            "run_finished",
            {
                "run_id": "fixture-run",
                "success": True,
                "steps": 4,
                "unique_packages_count": 1,
                "unique_activities_count": 2,
            },
        ),
    ]
    [(timeout, worker_thread)] = flushes
    assert timeout == 1.25
    assert worker_thread != loop_thread
