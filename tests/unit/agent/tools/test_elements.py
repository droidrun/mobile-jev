import asyncio

from mobilerun.core.screen import ScreenProvider

from mobilerun_agents.agent.tools.helpers import element_targets
from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
from tests.unit.device_fixtures import FakeDriver, fake_device
from tests.unit.screen_fixtures import screen_view


def test_widget_and_borrowed_label_use_smallest_container_and_toggle_allows_slack():
    elements = [
        {"index": 1, "bounds": "0,20,90,70", "descendants": 5},
        {"index": 2, "bounds": "5,25,70,65", "descendants": 4},
        {"index": 3, "bounds": "10,32,68,58", "text": "Dark mode", "isClickable": False},
        {
            "index": 4,
            "bounds": "45,33,65,57",
            "className": "Switch",
            "checkedState": "isChecked=True",
            "isClickable": False,
        },
        {"index": 5, "bounds": "45,30,73,60", "className": "Switch", "descendants": 0},
    ]
    labels = dict(element_targets(screen_view(elements=tuple(elements), input_size=(100, 100))))
    assert "Dark mode" not in labels[1]
    assert '"Dark mode" (switch) (on)' in labels[2]
    assert '"Dark mode" (switch)' in labels[5]


def test_element_targets_use_native_extent_not_resized_image():
    async def check():
        async with fake_device(driver=FakeDriver()) as device:
            screen = await ScreenProvider(device).observe(screenshot=True)
            projection = StepSnapshot.from_screen(screen)
            assert projection.ui.geometry.model_size == (1, 1)
            assert tuple(dict(element_targets(projection.ui))) == (1,)

    asyncio.run(check())
