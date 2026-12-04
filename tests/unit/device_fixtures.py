"""In-memory drivers and scripted native observations for add-on tests."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mobilerun_core import AsyncDevice, Observation, StateProvider

if TYPE_CHECKING:
    from mobilerun_agents.agent.tools.registry import ToolRegistry
    from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
    from tests.unit.agent.action_selector.fixtures import Turn


_PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)
_DEFAULT_VERBS = frozenset(
    {
        "tap",
        "swipe",
        "input_text",
        "press_button",
        "start_app",
        "uninstall_app",
        "open_deep_link",
        "get_apps",
        "get_ui_tree",
        "screenshot",
    }
)


class FakeDriver:
    """Caller-owned core driver with mutable inputs and a safe, ordered trace."""

    def __init__(
        self,
        *,
        platform: str = "android",
        device_id: str = "memory",
        supported: Collection[str] = _DEFAULT_VERBS,
        ui_tree: dict[str, Any] | None = None,
        screenshot_bytes: bytes = _PNG,
        apps: list[dict[str, Any]] | None = None,
        failures: Mapping[str, Exception] | None = None,
    ) -> None:
        self.platform = platform
        self.device_id = device_id
        self.supported = set(supported)
        self.supported_buttons = {"home", "back", "recent", "enter"}
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.ui_tree = (
            deepcopy(ui_tree)
            if ui_tree is not None
            else {
                "phone_state": {"packageName": "example.app"},
                "device_context": {"screen_bounds": {"width": 100, "height": 200}},
                "a11y_tree": [
                    {
                        "className": "EditText",
                        "isEditable": True,
                        "isFocused": True,
                        "boundsInScreen": {"left": 10, "top": 20, "right": 30, "bottom": 40},
                    }
                ],
            }
        )
        self.screenshot_bytes = screenshot_bytes
        self.apps = deepcopy(apps) if apps is not None else []
        self.failures = dict(failures or {})

    def _record(self, name: str, *args: object, **kwargs: object) -> None:
        self.calls.append((name, args, kwargs))
        if name in self.failures:
            raise self.failures[name]

    async def tap(self, x: int, y: int) -> None:
        self._record("tap", x, y)

    async def swipe(self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: float) -> None:
        self._record("swipe", x1, y1, x2, y2, duration_ms=duration_ms)

    async def input_text(
        self, text: str, *, clear: bool = False, humanize: bool = False, wpm: int = 0
    ) -> bool:
        self._record("input_text", "[redacted]", clear=clear, humanize=humanize, wpm=wpm)
        return True

    async def press_button(self, name: str) -> None:
        self._record("press_button", name)

    async def start_app(self, app_id: str, *, activity: str | None = None) -> str:
        self._record("start_app", app_id, activity=activity)
        return app_id

    async def uninstall_app(self, app_id: str) -> None:
        self._record("uninstall_app", app_id)

    async def open_deep_link(
        self, link: str, *, package: str | None = None, action: str | None = None
    ) -> None:
        self._record("open_deep_link", "[redacted]", package=package, action=action)

    async def get_apps(self, *, include_system: bool) -> list[dict[str, Any]]:
        self._record("get_apps", include_system=include_system)
        return deepcopy(self.apps)

    async def get_ui_tree(self, *, filter: bool = True) -> dict[str, Any]:
        self._record("get_ui_tree", filter=filter)
        return deepcopy(self.ui_tree)

    async def screenshot(self, *, hide_overlay: bool = False) -> bytes:
        self._record("screenshot", hide_overlay=hide_overlay)
        return self.screenshot_bytes


class ScriptedStateProvider(StateProvider):
    """Replay native reads in order, repeating the last result when exhausted."""

    def __init__(
        self,
        first: Observation | Exception,
        *rest: Observation | Exception,
        final: Observation | Exception | None = None,
        tree_supported: bool = True,
    ) -> None:
        self.tree_supported = tree_supported
        self.calls: list[tuple[str, bool]] = []
        self._states = (first, *rest)
        self._final = final
        self._index = 0

    def _read(self, method: str, screenshot: bool) -> Observation:
        self.calls.append((method, screenshot))
        if method == "get_final_state" and self._final is not None:
            state = self._final
        else:
            state = self._states[self._index]
            self._index = min(self._index + 1, len(self._states) - 1)
        if isinstance(state, Exception):
            raise state
        if not screenshot and state.screenshot is not None:
            return replace(
                state, screenshot=None, geometry=replace(state.geometry, screenshot_size=None)
            )
        return state

    async def get_state(self, *, screenshot: bool = False) -> Observation:
        return self._read("get_state", screenshot)

    async def get_final_state(self, *, screenshot: bool = False) -> Observation:
        return self._read("get_final_state", screenshot)


def fake_device(
    *, driver: object | None = None, platform: str = "android", **from_driver_options: Any
) -> AsyncDevice:
    """Wrap a supplied driver or create a default one without accessing hardware."""
    from_driver_options.setdefault("platform_hint", platform)
    return AsyncDevice.from_driver(
        FakeDriver(platform=platform) if driver is None else driver, **from_driver_options
    )


def device_turn(device: AsyncDevice, snapshot: StepSnapshot, registry: ToolRegistry) -> Turn:
    """Use the lane-provided projection and registry for an already configured device."""
    from tests.unit.agent.action_selector.fixtures import Turn

    return Turn(device=device, snapshot=snapshot, registry=registry)


async def execute_tool(turn: Turn, name: str, **arguments: object) -> object:
    from llama_index.core.tools import ToolSelection

    return await turn.registry.execute(
        ToolSelection(tool_id="test", tool_name=name, tool_kwargs=arguments), turn.ctx
    )
