"""Screenshot-only agents map normalized model points once before native dispatch."""

import asyncio
import json
from io import BytesIO

import pytest
from mobilerun.core.runs import ActionRecording
from mobilerun.core.screen import ScreenOptions, ScreenProvider
from PIL import Image

from mobilerun_agents.agent.action_selector.llm.image import ModelImage
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.device_fixtures import FakeDriver, device_turn, execute_tool, fake_device


def screenshot_driver():
    output = BytesIO()
    Image.new("RGB", (1080, 2400)).save(output, format="PNG")
    return FakeDriver(supported={"tap", "swipe", "screenshot"}, screenshot_bytes=output.getvalue())


def test_normalized_model_endpoints_and_native_recorded_pixels(tmp_path):
    async def check():
        driver = screenshot_driver()
        async with fake_device(driver=driver) as device:
            opts = ScreenOptions(normalized=True)
            screen = StepScreen(ScreenProvider(device, options=opts))
            snapshot = await screen.observe()
            assert not snapshot.ui.elements
            image = ModelImage.from_screen(screen.current(snapshot), Capabilities())
            assert image.data is not None
            assert image.geometry.to_device(0, 0) == (0, 0)
            assert image.geometry.to_device(500, 500) == (540, 1200)
            assert image.geometry.to_device(1000, 1000) == (1079, 2399)
            assert image.geometry.to_device(1000, 999) == (1079, 2397)
            with pytest.raises(ValueError, match="outside"):
                image.geometry.to_device(1001, 500)

            async with ActionRecording(device, runs_dir=tmp_path) as recorder:
                registry = ToolRegistry.from_tools(
                    device,
                    (),
                    ToolsConfig(),
                    screen=screen,
                    recorder=recorder,
                    native_names={"tap", "swipe"},
                )
                turn = device_turn(device, snapshot, registry)
                x, y = image.geometry.to_device(500, 500)
                result = await execute_tool(turn, "tap", x=x, y=y)
                assert result.success and result.summary == "tap (540, 1200)"
                swipe = await execute_tool(turn, "swipe", x1=500, y1=800, x2=500, y2=200)
                assert swipe.success
                invalid = await execute_tool(turn, "tap", x=1080, y=200)
                assert not invalid.success and "1080x2400" in invalid.summary
                recorder.finish("succeeded")
            assert [(name, args) for name, args, _ in driver.calls if name in {"tap", "swipe"}] == [
                ("tap", (540, 1200)),
                ("swipe", (500, 800, 500, 200)),
            ]
            rows = [
                json.loads(line)
                for line in (recorder.run_dir / "steps.jsonl").read_text().splitlines()
            ]
            assert [
                (row["action"], row["args"].get("x"), row["args"].get("y")) for row in rows
            ] == [
                ("tap", 540, 1200),
                ("swipe", None, None),
            ]

    asyncio.run(check())
