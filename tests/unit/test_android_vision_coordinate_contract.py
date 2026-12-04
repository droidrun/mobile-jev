"""Android vision pixels and native input pixels remain distinct."""

import asyncio
from dataclasses import replace
from io import BytesIO

import pytest
from mobilerun.core.screen import ScreenOptions, ScreenProvider
from mobilerun.utils.images import image_dimensions
from PIL import Image

from mobilerun_agents.agent.action_selector.llm.image import ModelImage
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.agent.action_selector.llm.resize import ModelResizePolicy
from mobilerun_agents.agent.tools.helpers import check_point
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, fake_device


def test_agent_image_size_and_mapping_agree_on_android():
    async def check():
        buf = BytesIO()
        Image.new("RGB", (1000, 2000)).save(buf, format="PNG")
        driver = FakeDriver(
            screenshot_bytes=buf.getvalue(),
            ui_tree={
                "a11y_tree": [],
                "device_context": {"screen_bounds": {"width": 1080, "height": 2400}},
            },
        )
        async with fake_device(driver=driver) as device:
            limits = Capabilities(max_image_side=500)
            options = ScreenOptions(vision_resize_policy=ModelResizePolicy(limits))
            screen = StepScreen(ScreenProvider(device, options=options))
            before = await screen.observe()
            snapshot, live = await screen.with_image(before)
            assert live is not None
            image = ModelImage.from_screen(live, limits)
            assert image.data is not None
            assert image_dimensions(image.data) == (250, 500) == snapshot.ui.geometry.model_size
            assert image.geometry.to_device(125, 250) == (540, 1200)
            assert live.ui.geometry.from_device(540, 1200) == (125, 250)
            assert check_point(1079, 2399, snapshot.ui.geometry) == (1079, 2399)
            with pytest.raises(ValueError, match="1080x2400"):
                check_point(1080, 2400, snapshot.ui.geometry)
            with pytest.raises(ValueError, match="outside"):
                image.geometry.to_device(250, 500)

    asyncio.run(check())


def test_android_image_without_input_extent_cannot_aim():
    async def check():
        async with fake_device(driver=FakeDriver()) as device:
            native = await device.observe(screenshot=True)
            device.state_provider = ScriptedStateProvider(
                replace(native, geometry=replace(native.geometry, input_size=None))
            )
            screen = StepScreen(ScreenProvider(device, options=ScreenOptions(normalized=True)))
            snapshot = await screen.observe(screenshot=True)
            live = screen.current(snapshot)
            assert live is not None and live.screenshot is not None
            assert snapshot.ui.geometry.input_size is None and not snapshot.ui.geometry.normalized
            with pytest.raises(ValueError, match="unavailable for this step"):
                check_point(0, 0, snapshot.ui.geometry)
            with pytest.raises(ValueError, match="dimensions are unavailable"):
                ModelImage.from_screen(live, Capabilities()).geometry.to_device(0, 0)

    asyncio.run(check())
