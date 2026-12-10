"""Allowlisted product events from a single workflow stream."""

import asyncio
from typing import Any

from mobilerun import telemetry

from mobilerun_agents.config.settings import get_agent_settings
from mobilerun_agents.config.user_config import AgentConfig, MobileConfig


class RunAnalytics:
    def __init__(
        self,
        run_id: str,
        *,
        goal: str,
        planner_llm: str,
        selector_llm: str,
        tools: list[str],
        max_steps: int,
        timeout: float | None,
        planner_vision: bool,
        selector_vision: bool,
        planning: bool,
        config: MobileConfig,
    ) -> None:
        self._run_id = run_id
        self._packages: set[str] = set()
        self._activities: set[tuple[str, str]] = set()
        self._previous: tuple[str, str | None] | None = None
        self._finished = False
        defaults = AgentConfig()
        custom_prompts = (
            {"system_prompt": "custom"}
            if config.agent.system_prompt != defaults.system_prompt
            else {}
        )
        custom_prompts.update(
            {
                name: "custom"
                for name in type(config.agent.decision).model_fields
                if name.endswith("_prompt")
                and getattr(config.agent.decision, name) != getattr(defaults.decision, name)
            }
        )
        properties: dict[str, Any] = {
            "run_id": run_id,
            "goal": goal,
            "llms": {
                "manager": planner_llm,
                "executor": selector_llm if planning else "None",
                "fast_agent": "None" if planning else selector_llm,
                "app_opener": "None",
            },
            "tools": ",".join(sorted(tools)),
            "max_steps": max_steps,
            "timeout": timeout,
            "vision": {
                "manager": planner_vision,
                "executor": selector_vision if planning else False,
                "fast_agent": False if planning else selector_vision,
            },
            "reasoning": planning,
            "enable_tracing": config.tracing.enabled,
            "custom_prompts": custom_prompts,
        }
        telemetry.capture("run_started", properties)

    def on_observe(self, package: str | None, activity: str | None, step: int) -> None:
        if self._finished or not package or (package, activity) == self._previous:
            return
        self._previous = package, activity
        self._packages.add(package)
        if activity:
            self._activities.add((package, activity))
        telemetry.capture(
            "app_visited",
            {
                "run_id": self._run_id,
                "package_name": package,
                "activity_name": activity,
                "step_number": step,
            },
        )

    async def finish(self, success: bool, steps: int) -> None:
        if self._finished:
            return
        self._finished = True
        telemetry.capture(
            "run_finished",
            {
                "run_id": self._run_id,
                "success": success,
                "steps": steps,
                "unique_packages_count": len(self._packages),
                "unique_activities_count": len(self._activities),
            },
        )
        await asyncio.to_thread(
            telemetry.flush, get_agent_settings().MOBILERUN_FINALIZE_TELEMETRY_SECONDS
        )
