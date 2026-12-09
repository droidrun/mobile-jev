import inspect
from typing import get_type_hints

from mobilerun_agents.agent.action_selector import base
from mobilerun_agents.agent.models.selection import SelectedCall, Selection
from mobilerun_agents.agent.planner import Planner


def test_selector_accepts_context_device_memory_and_registry():
    assert tuple(inspect.signature(base.ActionSelector.select).parameters) == (
        "self",
        "ctx",
        "device",
        "memory",
        "registry",
    )
    assert not hasattr(base.ActionSelector, "bind")
    call = SelectedCall(tool_id="1", tool_name="wait", tool_kwargs={})
    assert Selection(calls=[call]).calls == [call]


def test_selector_and_planner_accept_package_owned_turn_inputs():
    for method in (base.ActionSelector.select, Planner.plan):
        hints = get_type_hints(method)
        assert hints["ctx"].__origin__.__module__.startswith("mobilerun_agents.")
        assert hints["memory"].__origin__.__module__.startswith("mobilerun_agents.")
