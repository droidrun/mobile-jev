from dataclasses import replace
from typing import Literal

import pytest
from llama_index.core.tools import ToolSelection
from mobilerun.core.extensions import Extension, function
from mobilerun.core.operator import Operator
from mobilerun.core.screen import ScreenOptions, ScreenProvider
from mobilerun_core import UnsupportedOperation

from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import FakeDriver, fake_device


@pytest.mark.anyio
async def test_atomic_expands_only_finite_nonsensitive_addon_choices():
    @tool
    async def mode(value: Literal["on", "off"], quiet: bool) -> None:
        """Change mode."""

    @tool
    async def free(value: str) -> None:
        """Read a value."""

    @tool(sensitive_parameters=frozenset({"value"}))
    async def secret(value: Literal["a", "b"]) -> None:
        """Use a secret."""

    async with fake_device() as phone:
        registry = ToolRegistry.from_tools(
            phone, [mode, free, secret], ToolsConfig(max_schema_combinations=4), native_names=()
        )
        options = await registry.atomic_tools(exclude={"wait"})
        assert {a.action.name for a in options} == {"mode", "complete"}
        assert [a.action.arguments for a in options if a.action.name == "mode"] == [
            {"quiet": False, "value": "off"},
            {"quiet": False, "value": "on"},
            {"quiet": True, "value": "off"},
            {"quiet": True, "value": "on"},
        ]
        assert [a.action.arguments for a in options if a.action.name == "complete"] == [
            {"success": True},
            {"success": False},
        ]
        limited = ToolRegistry.from_tools(phone, [mode], ToolsConfig(max_schema_combinations=3))
        assert "mode" not in {a.action.name for a in await limited.atomic_tools()}


@pytest.mark.anyio
async def test_compiled_alias_projects_once_and_resolves_to_its_canonical_parent():
    compiled, called = [], []

    def choices(bound):
        compiled.append(True)

        async def quiet() -> None:
            """Set quiet mode."""
            await bound("quiet")

        return (quiet,)

    class Settings(Extension):
        @function(to_atomic=choices, sensitive_parameters=("mode",))
        async def set_mode(self, mode: str) -> None:
            """Set the mode."""
            called.append(mode)

        @function
        async def set_flag(self, enabled: bool) -> None:
            """Set the flag without declaring atomic options."""

    operator = Operator(extensions=(Settings(name="settings"),))
    async with fake_device() as phone:
        registry = ToolRegistry.from_tools(
            phone,
            (),
            ToolsConfig(),
            native_names=(),
            extensions=operator.extensions,
        )
        turn = Turn(device=phone, registry=registry)
        options = await registry.atomic_tools(exclude={"complete", "wait"})
        assert [(a.action.name, a.action.arguments, a.action.scope) for a in options] == [
            ("settings__quiet", {}, "extension")
        ]
        assert await registry.atomic_tools(exclude={"complete", "wait", "settings.set_mode"}) == ()
        call = ToolSelection(tool_id="x", tool_name=options[0].action.name, tool_kwargs={})
        assert registry.resolve(call).tool_name == "settings.set_mode"
        await registry.execute(call, turn.ctx)
        assert compiled == [True] and called == ["quiet"]


@pytest.mark.anyio
@pytest.mark.parametrize("normalized", [False, True])
async def test_swipe_atomic_uses_native_pixels_for_dispatch(normalized, monkeypatch):
    driver = FakeDriver(supported={"swipe", "get_ui_tree"})
    async with fake_device(driver=driver) as phone:
        info = phone.info()
        monkeypatch.setattr(phone, "info", lambda: replace(info, backend="cloud"))
        screen = StepScreen(ScreenProvider(phone, options=ScreenOptions(normalized=normalized)))
        snapshot = await screen.observe()
        registry = ToolRegistry.from_tools(
            phone, (), ToolsConfig(), screen=screen, native_names={"swipe"}
        )
        assert not any(a.action.name == "swipe" for a in await registry.atomic_tools())
        turn = Turn(device=phone, registry=registry, snapshot=snapshot)
        choices = await registry.atomic_tools(snapshot=snapshot)
        swipe = next(a for a in choices if a.action.name == "swipe")
        assert swipe.action.arguments == {"x1": 50, "y1": 40, "x2": 50, "y2": 159, "ms": 500}
        selected = ToolSelection(
            tool_id="x", tool_name=swipe.action.name, tool_kwargs=dict(swipe.action.arguments)
        )
        output = await registry.execute(selected, turn.ctx)
        assert output.success
        verb, args, options = driver.calls[-1]
        assert verb == "swipe" and args == (50, 40, 50, 159)
        assert type(options["duration_ms"]) is int and options["duration_ms"] == 500


@pytest.mark.anyio
async def test_atomic_apps_prioritize_named_goal():
    driver = FakeDriver(
        supported={"start_app", "get_apps"},
        apps=[{"app_id": "org.maps", "label": "Maps"}, {"app_id": "org.notes", "label": "Notes"}],
    )
    async with fake_device(driver=driver) as phone:
        registry = ToolRegistry.from_tools(phone, (), ToolsConfig(), native_names={"start_app"})
        choices = await registry.atomic_tools(goal="Read a note in Notes")
        assert [(a.action.arguments, a.label) for a in choices if a.action.name == "start_app"] == [
            ({"app_id": "org.notes"}, "start_app Notes"),
            ({"app_id": "org.maps"}, "start_app Maps"),
        ]
        assert driver.calls == [("get_apps", (), {"include_system": True})]


@pytest.mark.anyio
@pytest.mark.parametrize("declared", [False, True])
async def test_atomic_apps_missing_inventory_leaves_other_options(declared):
    driver = FakeDriver(
        supported={"start_app", "get_apps"} if declared else {"start_app"},
        failures={
            "get_apps": UnsupportedOperation(verb="list_apps", backend="fixture", reason="none")
        },
    )
    async with fake_device(driver=driver) as phone:
        registry = ToolRegistry.from_tools(phone, (), ToolsConfig(), native_names={"start_app"})
        assert {a.action.name for a in await registry.atomic_tools(exclude={"wait"})} == {
            "complete"
        }


@pytest.mark.anyio
async def test_key_uses_core_parameter_for_name_or_code():
    driver = FakeDriver(supported={"press_button"})
    async with fake_device(driver=driver) as phone:
        registry = ToolRegistry.from_tools(phone, (), ToolsConfig(), native_names={"key"})
        key = registry.by_name["key"]
        assert set(key.metadata.get_parameters_dict()["properties"]) == {"name_or_code"}
        choices = await registry.atomic_tools(exclude={"complete", "wait"})
        assert {a.action.arguments["name_or_code"] for a in choices} == set(
            phone.capabilities["buttons"]
        )
        assert any(a.action.arguments == {"name_or_code": "home"} for a in choices)
        assert (
            registry.validate(
                ToolSelection(tool_id="code", tool_name="key", tool_kwargs={"name_or_code": 3})
            )
            is None
        )


@pytest.mark.anyio
@pytest.mark.parametrize("native", [False, True])
async def test_llm_keeps_extension_alias_and_does_not_remap_extension_coordinates(native):
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, ToolCallBlock

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    class Settings(Extension):
        @function
        async def point(self, x: int, y: int) -> int:
            """Set an abstract point, unrelated to phone coordinates."""
            return x + y

    class Selector(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return native

        async def _achat(self, messages, **kwargs):
            if native:
                assert "settings__point" in {tool.metadata.get_name() for tool in kwargs["tools"]}
                return ChatResponse(
                    message=ChatMessage(
                        role="assistant",
                        blocks=[
                            ToolCallBlock(
                                tool_name="settings__point", tool_kwargs={"x": 1200, "y": 30}
                            )
                        ],
                    )
                )
            assert "settings__point: Set an abstract point" in messages[0].content
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        '<function_calls><invoke name="settings__point"><parameter name="x">1200</parameter>'
                        '<parameter name="y">30</parameter></invoke></function_calls>'
                    ),
                )
            )

    operator = Operator(extensions=(Settings(name="settings"),))
    async with fake_device() as device:
        screen = StepScreen(ScreenProvider(device))
        snapshot = await screen.observe(screenshot=False)
        registry = ToolRegistry.from_tools(
            device,
            (),
            ToolsConfig(),
            extensions=operator.extensions,
            screen=screen,
            native_names=(),
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        [call] = (await turn.select(Selector("off"))).calls
        assert call.tool_name == "settings__point" and call.tool_kwargs == {"x": 1200, "y": 30}
        assert registry.resolve(call).tool_name == "settings.point"
        assert (await registry.execute(call, turn.ctx)).success
