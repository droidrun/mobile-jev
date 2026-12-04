import asyncio
import base64
import json
from dataclasses import replace

import pytest
from llama_index.core.tools import ToolSelection
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.context import ContextItem
from mobilerun.utils.redaction import Redactor, secret_scope
from mobilerun_core import Action
from workflows import Context, Workflow, step
from workflows.context.serializers import JsonSerializer
from workflows.events import StartEvent, StopEvent

from mobilerun_agents.agent.action_selector.llm.image import ModelImage
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.agent.memory import read_memory
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.core.state import (
    ActionRecord,
    AgentState,
    JevAbstention,
    PlanningState,
    SubgoalResult,
    TerminalStatus,
)
from mobilerun_agents.config.user_config import MobileConfig, ToolsConfig
from tests.unit.device_fixtures import (
    FakeDriver,
    ScriptedStateProvider,
    device_turn,
    execute_tool,
    fake_device,
)


async def _tap_index(device, screen, snapshot):
    registry = ToolRegistry.from_tools(
        device, (), ToolsConfig(), screen=screen, native_names={"tap_element"}
    )
    turn = device_turn(device, snapshot, registry)
    return await execute_tool(turn, "tap_element", index=1)


def test_live_observation_keeps_prefilled_password_field_targetable():
    marker = "fixture-prefilled-password"

    async def check():
        driver = FakeDriver(
            ui_tree={
                "a11y_tree": {
                    "isPassword": True,
                    "resourceId": "login_password",
                    "className": "android.widget.EditText",
                    "text": marker,
                    "boundsInScreen": {"left": 10, "top": 10, "right": 70, "bottom": 30},
                    "children": [],
                },
                "phone_state": {"packageName": "example.app"},
                "device_context": {"screen_bounds": {"width": 100, "height": 100}},
            }
        )

        async def approve(action, args):
            return action == "device.tap_element"

        async with fake_device(driver=driver, hitl_gate=approve) as device:
            screen = StepScreen(ScreenProvider(device))
            snapshot = await screen.observe()
            assert (await _tap_index(device, screen, snapshot)).success
            assert [call for call in driver.calls if call[0] == "tap"] == [("tap", (40, 20), {})]
            return snapshot

    snapshot = asyncio.run(check())
    field = snapshot.ui.element(1)
    assert field is not None and field.label == "***"
    assert '1. "***" - (10,10,70,30)' in snapshot.ui.formatted_text
    assert marker not in snapshot.ui.formatted_text and marker not in snapshot.ui.focused_text


def test_observation_keeps_image_but_masks_active_secret_in_live_text():
    marker = "fixture-active-scope-canary"

    async def run():
        async with fake_device(driver=FakeDriver()) as device:
            native = await device.observe(screenshot=True)
            scripted = ScriptedStateProvider(replace(native, focused_text=marker))
            device.state_provider = scripted
            redactor = Redactor()
            redactor.remember_sensitive((marker,))
            screen = StepScreen(ScreenProvider(device, redactor=redactor))
            with secret_scope(redactor=redactor):
                snapshot = await screen.observe(screenshot=True)
                assert marker not in snapshot.model_dump_json()
                assert snapshot.ui.focused_text == "***"
                live = screen.current(snapshot)
                assert live is not None and live.screenshot
            assert device.state_provider is scripted

    asyncio.run(run())


class AgentProbe(Workflow):
    @step
    async def start(self, ctx: Context[AgentState], ev: StartEvent) -> StopEvent:
        return StopEvent()


class PlanningProbe(Workflow):
    @step
    async def start(self, ctx: Context[PlanningState], ev: StartEvent) -> StopEvent:
        return StopEvent()


def test_native_context_round_trip():
    async def check():
        call = ToolSelection(
            tool_id="call_7",
            tool_name="tap",
            tool_kwargs={"index": 1, "nested": [None, {"value": True}]},
        )
        async with fake_device(driver=FakeDriver()) as device:
            screen = StepScreen(ScreenProvider(device))
            snapshot = await screen.observe(
                screenshot=True,
                device_context=(ContextItem(source="fixture", kind="status", data={"ok": True}),),
            )
            live = screen.current(snapshot)
            assert live is not None and live.screenshot is not None
            pixels = live.screenshot
            target = live.element(1)
        assert snapshot.fingerprint is not None
        expected = AgentState(
            goal="tap",
            current=snapshot,
            actions=[
                ActionRecord(
                    step=1,
                    action=Action(call.tool_name, call.tool_kwargs, "tool"),
                    call_id=call.tool_id,
                    ok=True,
                    summary="tapped",
                    before=snapshot,
                )
            ],
            outcome=TerminalStatus(success=True, reason="complete"),
        )
        serializer = JsonSerializer()
        flow = AgentProbe()
        ctx = Context(flow)
        await ctx.store.set_state(expected)
        payload = ctx.to_dict(serializer=serializer)
        encoded = json.dumps(payload)
        assert base64.b64encode(pixels).decode() not in encoded
        assert target.observation_id not in encoded and "node_id" not in encoded
        restored = await Context.from_dict(
            flow, json.loads(encoded), serializer=serializer
        ).store.get_state()
        assert restored.model_dump(mode="json") == expected.model_dump(mode="json")
        assert restored.outcome is not None and restored.outcome.message is None
        assert restored.actions[0].action == Action(call.tool_name, call.tool_kwargs, "tool")
        assert restored.actions[0].call_id == call.tool_id
        assert restored.actions[0].before.ui.geometry.input_size == (100, 200)
        assert screen.current(restored.current) is None
        assert restored.current.fingerprint == snapshot.fingerprint

        plan = PlanningState(
            goal="tap",
            plan=["tap"],
            results=[
                SubgoalResult(
                    subgoal="tap",
                    status=TerminalStatus(
                        success=True,
                        reason="complete",
                        jev_abstention=JevAbstention(
                            choice="fixture-protected-value",
                            confidence=None,
                            target_confidence=None,
                            cutoff=0.5,
                            thought="fixture-protected-value",
                            choices="fixture-protected-value",
                        ),
                    ),
                    before_screen=("shop", "List"),
                    after_screen=("shop", "Detail"),
                    screen_changed=True,
                )
            ],
            planner_turns=1,
            executor_steps=4,
            actions=[
                expected.actions[0],
                ActionRecord(
                    step=4,
                    action=Action("wait", {}, "tool"),
                    call_id="call_8",
                    ok=True,
                    summary="waited",
                    before=snapshot,
                ),
            ],
            current=snapshot,
            notes=["First child reached the target"],
            max_steps=12,
        )
        flow = PlanningProbe()
        ctx = Context(flow)
        await ctx.store.set_state(plan)
        saved_plan = ctx.to_dict(serializer=serializer)
        plan_payload = json.dumps(saved_plan)
        assert base64.b64encode(pixels).decode() not in plan_payload
        restored_plan = Context.from_dict(flow, json.loads(plan_payload), serializer=serializer)
        restored_state = await restored_plan.store.get_state()
        assert restored_state.results[0].status.message is None
        abstention = restored_state.results[0].status.jev_abstention
        assert abstention is not None
        assert (
            abstention.choice
            == abstention.thought
            == abstention.choices
            == "fixture-protected-value"
        )
        assert [(record.step, record.call_id) for record in restored_state.actions] == [
            (1, "call_7"),
            (4, "call_8"),
        ]

        async def render_memory(context, state):
            memory = RunMemory.for_planner(MobileConfig(), state, "android")
            try:
                return (await read_memory(memory, context))[0].content
            finally:
                await memory.aclose()

        before = await render_memory(ctx, plan)
        after = await render_memory(restored_plan, restored_state)
        assert before == after
        assert "First child reached the target" in after
        assert "Latest executor subgoal result: Succeeded: tap" in after
        assert "Screen: shop/List → shop/Detail (changed)" in after

    asyncio.run(check())


def test_restored_index_never_dispatches_saved_index():
    async def check():
        driver = FakeDriver()
        async with fake_device(driver=driver) as device:
            observation = await device.observe()
            driver.calls.clear()
            provider = ScriptedStateProvider(observation, observation)
            device.state_provider = provider
            screen = StepScreen(ScreenProvider(device))
            snapshot = await screen.observe()
            restored = StepSnapshot.model_validate_json(snapshot.model_dump_json())
            result = await _tap_index(device, screen, restored)
            assert not result.success and "StaleElement" in result.summary
            assert provider.calls == [("get_state", False)]
            assert driver.calls == []

    asyncio.run(check())


def test_lazy_image_replaces_prompt_and_mapping_together():
    async def check():
        async with fake_device(driver=FakeDriver()) as device:
            native = await device.observe(screenshot=True)
            assert native.elements
            changed = replace(native, focused_text="after")
            provider = ScriptedStateProvider(native, changed)
            device.state_provider = provider
            screen = StepScreen(ScreenProvider(device))
            before = await screen.observe()
            after, live = await screen.with_image(before)
            assert before.ui.focused_text != "after"
            assert after.ui.focused_text == "after"
            assert screen.current(before) is None
            assert screen.current(after) is live and live is not None
            image = ModelImage.from_screen(live, Capabilities())
            assert image.data == live.screenshot
            assert image.geometry.to_device(0, 0) == (0, 0)
            with pytest.raises(ValueError):
                image.geometry.to_device(1, 0)
            assert await screen.with_image(after) == (after, live)
            assert provider.calls == [("get_state", False), ("get_state", True)]

    asyncio.run(check())


def test_screen_comparison_ignores_image_formatting_but_detects_visible_text_changes():
    async def check():
        async with fake_device(driver=FakeDriver()) as device:
            native = await device.observe(screenshot=True)
            assert native.elements
            renamed = replace(native, elements=(replace(native.elements[0], text="Renamed"),))
            device.state_provider = ScriptedStateProvider(native, native, renamed)
            screen = StepScreen(ScreenProvider(device))
            with_image = await screen.observe(screenshot=True)
            without_image = await screen.observe(screenshot=False)
            changed = await screen.observe(screenshot=False)
            assert with_image.ui.formatted_text != without_image.ui.formatted_text
            assert (
                with_image.ui.geometry.project_bounds(with_image.ui.elements[0].bounds)
                != without_image.ui.elements[0].bounds
            )
            assert with_image.fingerprint == without_image.fingerprint == changed.fingerprint
            restored = StepSnapshot.model_validate_json(with_image.model_dump_json())
            assert restored.compare(without_image) is False
            assert without_image.compare(restored) is False
            assert without_image.compare(changed) is True

    asyncio.run(check())


def test_index_revalidates_original_target_after_approval():
    async def check():
        driver = FakeDriver()
        approvals = []

        async def approve(action, args):
            approvals.append(action)
            return True

        async with fake_device(driver=driver, hitl_gate=approve) as device:
            native = await device.observe()
            driver.calls.clear()
            assert native.elements
            moved = replace(
                native, elements=tuple(replace(e, bounds=(0, 0, 1, 1)) for e in native.elements)
            )
            scripted = ScriptedStateProvider(native, moved)
            device.state_provider = scripted
            screen = StepScreen(ScreenProvider(device))
            snapshot = await screen.observe()
            result = await _tap_index(device, screen, snapshot.model_copy(deep=True))
            assert not result.success and "StaleElement" in result.summary
            assert approvals == ["device.tap_element"]
            assert scripted.calls == [("get_state", False), ("get_state", False)]
            assert driver.calls == []

    asyncio.run(check())
