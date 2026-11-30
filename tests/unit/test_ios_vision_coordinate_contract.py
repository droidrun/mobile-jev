"""A 3× iOS screenshot maps to points without probing or swapping providers."""

import asyncio
from dataclasses import replace
from io import BytesIO

import pytest
from mobilerun.core.screen import ScreenOptions, ScreenProvider
from PIL import Image

from mobilerun_agents.agent.action_selector.llm.image import ModelImage
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.agent.action_selector.llm.resize import ModelResizePolicy
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.device_fixtures import (
    FakeDriver,
    ScriptedStateProvider,
    device_turn,
    execute_tool,
    fake_device,
)


class IOSDriver(FakeDriver):
    observation_format = "ios-legacy"


def ios_driver():
    buf = BytesIO()
    Image.new("RGB", (1320, 2868)).save(buf, format="PNG")
    return IOSDriver(
        platform="ios",
        screenshot_bytes=buf.getvalue(),
        ui_tree={
            "a11y_tree": [{"type": "Cell", "label": "General", "rect": "20,200,400,44"}],
            "device_context": {"screen_bounds": {"width": 440, "height": 956}},
        },
    )


def test_ios_projects_pixels_but_dispatches_points():
    async def check():
        driver = ios_driver()
        async with fake_device(driver=driver) as device:
            limits = Capabilities(max_image_side=1434)
            options = ScreenOptions(vision_resize_policy=ModelResizePolicy(limits))
            screen = StepScreen(ScreenProvider(device, options=options))
            snapshot = await screen.observe(screenshot=True)
            live = screen.current(snapshot)
            assert live is not None
            assert snapshot.ui.geometry.model_size == (660, 1434)
            assert snapshot.ui.geometry.input_size == (440, 956)
            image = ModelImage.from_screen(live, limits)
            assert live.ui.geometry.from_device(220, 478) == (330, 717)
            x, y = image.geometry.to_device(330, 717)
            registry = ToolRegistry.from_tools(
                device, (), ToolsConfig(), screen=screen, native_names={"tap"}
            )
            result = await execute_tool(device_turn(device, snapshot, registry), "tap", x=x, y=y)
            assert result.success
            assert [args for name, args, _ in driver.calls if name == "tap"] == [(220, 478)]

    asyncio.run(check())


def test_failed_image_read_does_not_replace_previous_geometry():
    async def check():
        async with fake_device(driver=ios_driver()) as device:
            native = await device.observe(screenshot=True)
            provider = ScriptedStateProvider(
                native,
                RuntimeError("image read failed"),
                replace(native, geometry=replace(native.geometry, input_size=None)),
            )
            device.state_provider = provider
            screen = StepScreen(ScreenProvider(device))
            before = await screen.observe(screenshot=True)
            live = screen.current(before)
            assert live is not None
            image = ModelImage.from_screen(live, Capabilities())
            with pytest.raises(RuntimeError, match="image read failed"):
                await screen.observe(screenshot=True)
            assert screen.current(before) is live
            missing = await screen.observe(screenshot=True)
            assert missing.ui.geometry.input_size is None
            width, height = image.geometry.model_size
            assert image.geometry.to_device(width // 2, height // 2) == (220, 478)
            assert device.state_provider is provider

    asyncio.run(check())
