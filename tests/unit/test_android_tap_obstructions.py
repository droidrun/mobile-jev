"""Android prompt indices go through core's native obstruction checks."""

import asyncio
import json

import pytest
from mobilerun.core.runs import ActionRecording
from mobilerun.core.screen import ScreenOptions, ScreenProvider

from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.device_fixtures import FakeDriver, device_turn, execute_tool, fake_device


def node(text, bounds=(0, 0, 1000, 400), children=(), **properties):
    return {
        "text": text,
        "className": "android.widget.Button",
        "boundsInScreen": dict(zip(("left", "top", "right", "bottom"), bounds, strict=True)),
        "windowId": 7,
        "drawingOrder": 1,
        "isClickable": True,
        "isVisibleToUser": True,
        "children": list(children),
        **properties,
    }


def driver_for(children):
    return FakeDriver(
        ui_tree={
            "a11y_tree": node("root", children=children, isClickable=False),
            "device_context": {"screen_bounds": {"width": 1080, "height": 2400}},
        }
    )


async def pick(driver, label, normalized=False):
    async def approve(action, args):
        return action == "device.tap_element"

    async with fake_device(driver=driver, hitl_gate=approve) as device:
        screen = StepScreen(ScreenProvider(device, options=ScreenOptions(normalized=normalized)))
        snapshot = await screen.observe()
        registry = ToolRegistry.from_tools(
            device, (), ToolsConfig(), screen=screen, native_names={"tap_element"}
        )
        turn = device_turn(device, snapshot, registry)
        row = next(row for row in snapshot.ui.elements if row.label == label)
        result = await execute_tool(turn, "tap_element", index=row.index)
        taps = [args for name, args, _ in driver.calls if name == "tap"]
        return result, taps, snapshot


@pytest.mark.parametrize("overlay_first", [False, True])
def test_indexed_actions_avoid_occluding_sibling_regardless_of_prompt_order(overlay_first):
    children = [node("target"), node("overlay", (300, 0, 700, 400), drawingOrder=8)]
    if overlay_first:
        children.reverse()
    result, taps, _ = asyncio.run(pick(driver_for(children), "target"))
    assert result.success
    [(x, y)] = taps
    assert 0 <= x < 1000 and 0 <= y < 400
    assert not 300 <= x < 700


@pytest.mark.parametrize("joint", [False, True])
def test_fully_covered_target_fails_without_dispatching_a_tap(joint):
    blockers = (
        [
            node("left", (0, 0, 500, 400), drawingOrder=2),
            node("right", (500, 0, 1000, 400), drawingOrder=3),
        ]
        if joint
        else [node("overlay", drawingOrder=2)]
    )
    result, taps, _ = asyncio.run(pick(driver_for([node("target"), *blockers]), "target"))
    assert not result.success
    assert taps == []


@pytest.mark.parametrize(("label", "point"), [("row", (500, 200)), ("child", (900, 200))])
def test_independent_child_and_parent_keep_their_own_tap_targets(label, point):
    driver = driver_for([node("row", children=[node("child", (800, 0, 1000, 400))])])
    result, taps, snapshot = asyncio.run(pick(driver, label))
    assert result.success
    assert taps == [point]
    assert [row.index for row in snapshot.ui.elements] == [1, 2, 3]


def test_normalized_indexed_actions_tap_native_pixels():
    driver = driver_for([node("send", (930, 2150, 1050, 2270))])
    result, taps, snapshot = asyncio.run(pick(driver, "send", normalized=True))
    assert "(861,895,972,945)" in snapshot.ui.formatted_text
    assert result.success
    assert taps == [(990, 2210)]


def test_normalized_indexed_tap_records_native_pixels(tmp_path):
    async def approve(action, args):
        return action == "device.tap_element"

    async def check():
        driver = driver_for([node("send", (930, 2150, 1050, 2270))])
        async with fake_device(driver=driver, hitl_gate=approve) as device:
            opts = ScreenOptions(normalized=True)
            async with ActionRecording(device, runs_dir=tmp_path) as recorder:
                screen = StepScreen(
                    ScreenProvider(device, options=opts, redactor=recorder.redactor)
                )
                snapshot = await screen.observe()
                registry = ToolRegistry.from_tools(
                    device,
                    (),
                    ToolsConfig(),
                    screen=screen,
                    recorder=recorder,
                    native_names={"tap_element"},
                )
                turn = device_turn(device, snapshot, registry)
                assert (await execute_tool(turn, "tap_element", index=2)).success
                recorder.finish("succeeded")
            [line] = (recorder.run_dir / "steps.jsonl").read_text().splitlines()
            row = json.loads(line)
            assert row["schema_version"] == 2
            assert row["action"] == "tap"
            assert row["args"] == {"x": 990, "y": 2210}
            assert [args for name, args, _ in driver.calls if name == "tap"] == [(990, 2210)]

    asyncio.run(check())
