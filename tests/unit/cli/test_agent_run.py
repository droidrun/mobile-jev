import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from llama_index.core.llms import MockLLM
from mobilerun.cli.base import menu, prompts
from mobilerun.cli.devices.base import device as device_cli
from mobilerun.cli.devices.utils.connection import device as connection_cli
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.models.results import ExecutionResult
from mobilerun_core import DeviceDescriptor, HitlDenied

from mobilerun_agents import AgentOperator, PlanningOperator
from mobilerun_agents.agent.action_selector import loader
from mobilerun_agents.agent.action_selector.decision_model.base import DecisionSelector
from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.cli.agent.run import run
from mobilerun_agents.config.loader import ConfigLoader
from tests.unit.device_fixtures import FakeDriver, fake_device


@pytest.fixture
def connection(monkeypatch):
    driver = FakeDriver()
    run_client = SimpleNamespace(driver=driver, list_devices=AsyncMock(), connect=AsyncMock())

    @asynccontextmanager
    async def opened(*, base_url, cloud, hitl_gate):
        async with AsyncExitStack() as stack:

            async def connect(identifier, **options):
                run_client.device = await stack.enter_async_context(
                    fake_device(driver=driver, hitl_gate=hitl_gate)
                )
                return run_client.device

            run_client.connect.side_effect = connect
            yield run_client

    monkeypatch.setattr(device_cli, "open_client", opened)
    return run_client


def test_keyboard_interrupt_exits_with_130_without_traceback(monkeypatch, connection):
    module = import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(module, "build_setup", AsyncMock(side_effect=KeyboardInterrupt))
    result = CliRunner().invoke(run, ["do something", "serial"])
    assert result.exit_code == 130
    assert "Traceback" not in result.output


def test_failed_operator_result_exits_one(monkeypatch, connection):
    module = import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))

    monkeypatch.setattr(
        AgentOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=False, answer="failed", device="memory")),
    )
    result = CliRunner().invoke(run, ["goal", "serial"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)


def test_installed_operator_can_be_selected(monkeypatch, connection):
    module = import_module("mobilerun_agents.cli.agent.run")
    plugin = Mock(do=AsyncMock(return_value=Mock(success=True)))
    factory = Mock(return_value=plugin)
    loader = Mock(return_value=factory)
    monkeypatch.setattr(module, "load_operator", loader, raising=False)
    result = CliRunner().invoke(run, ["goal", "serial", "--operator", "custom"])
    assert result.exit_code == 0, result.output
    loader.assert_called_once_with("custom")
    factory.assert_called_once_with(extensions=())
    plugin.do.assert_awaited_once_with(connection.device, "goal", max_steps=None)


def test_plugin_constructor_type_error_is_reported_without_traceback(monkeypatch, connection):
    module = import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(
        module, "load_operator", Mock(return_value=Mock(side_effect=TypeError("bad constructor")))
    )
    result = CliRunner().invoke(run, ["goal", "serial", "--operator", "custom"])
    assert result.exit_code == 1
    assert "custom" in result.output
    assert "bad constructor" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("setting", ["agent", "recording"])
def test_plugin_rejects_config_mask_options(monkeypatch, connection, setting):
    from mobilerun_agents.config.user_config import MobileConfig

    module = import_module("mobilerun_agents.cli.agent.run")
    config = MobileConfig()
    if setting == "agent":
        config.agent.mask_screens = True
    else:
        config.recording.mask_recordings = True
    monkeypatch.setattr(module, "load_config", lambda _: config)
    loader = Mock()
    monkeypatch.setattr(module, "load_operator", loader)
    result = CliRunner().invoke(run, ["goal", "serial", "--operator", "custom"])
    assert result.exit_code == 2
    assert "--operator cannot be combined" in result.output
    loader.assert_not_called()


@pytest.mark.parametrize("no_record", [False, True])
def test_cli_loads_operator_entry_point(monkeypatch, connection, tmp_path, no_record):
    from importlib.metadata import EntryPoint

    from mobilerun.core.operator.helpers import plugins
    from mobilerun.core.runs import recording_policy

    (tmp_path / "custom_operator.py").write_text(
        "PLUGIN_API_VERSION = 1\n"
        "from mobilerun.core.operator import Operator\n"
        "from mobilerun.core.runs import recording_policy\n"
        "from mobilerun.models.results import ExecutionResult\n"
        "class CustomOperator(Operator):\n"
        "    async def _execute(self, device, instruction, **kwargs):\n"
        "        assert recording_policy()[0] == (instruction == 'record')\n"
        "        return ExecutionResult(success=True, answer=instruction, device='fake')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint(
        name="custom", value="custom_operator:CustomOperator", group="mobilerun.operators"
    )
    monkeypatch.setattr(plugins, "discover", lambda group: {"custom": entry})
    goal = "do not record" if no_record else "record"
    flags = ["--no-record"] if no_record else []
    result = CliRunner().invoke(run, [goal, "serial", "--operator", "custom", *flags])
    assert result.exit_code == 0, result.exception
    assert recording_policy()[0]


@pytest.mark.parametrize("flag,value", [("--setup", "named"), ("--vision", "off")])
def test_plugin_options_conflict_before_loading_config_or_connecting(monkeypatch, flag, value):
    module = import_module("mobilerun_agents.cli.agent.run")
    config = Mock(side_effect=AssertionError("loaded agent config"))
    device_config = Mock(side_effect=AssertionError("loaded device config"))
    client = Mock(side_effect=AssertionError("opened client"))
    monkeypatch.setattr(module, "load_config", config)
    monkeypatch.setattr(device_cli.ConfigLoader, "load", device_config)
    monkeypatch.setattr(device_cli, "open_client", client)

    result = CliRunner().invoke(run, ["goal", "serial", flag, value, "--operator", "custom"])

    assert result.exit_code == 2, result.exception
    assert "--operator cannot be combined with --setup, --vision, --mask" in result.output
    config.assert_not_called()
    device_config.assert_not_called()
    client.assert_not_called()


@pytest.mark.parametrize("planner", [None, object()])
@pytest.mark.parametrize("flags", [[], ["--no-record"]])
def test_recording_override_is_forwarded_to_the_selected_operator(
    monkeypatch, connection, planner, flags
):
    module = import_module("mobilerun_agents.cli.agent.run")
    spec = Mock(planner=planner)
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=spec))
    operator = Mock(do=AsyncMock(return_value=Mock(success=True)))
    agent, planning = Mock(return_value=operator), Mock(return_value=operator)
    monkeypatch.setattr(module, "AgentOperator", agent)
    monkeypatch.setattr(module, "PlanningOperator", planning)

    result = CliRunner().invoke(run, ["goal", "serial", *flags])

    assert result.exit_code == 0, result.output
    if planner is None:
        agent.assert_called_once_with(
            selector=spec.selector,
            full_evidence=False,
            mask_screens=False,
            mask_recordings=False,
        )
        planning.assert_not_called()
    else:
        planning.assert_called_once_with(
            planner=planner,
            executor=spec.executor,
            full_evidence=False,
            mask_screens=False,
            mask_recordings=False,
        )
        agent.assert_not_called()


@pytest.mark.parametrize(
    ("flags", "screen_mask", "recording_mask"),
    [
        ([], False, False),
        (["--mask"], True, False),
        (["--mask-recording"], False, True),
        (["--mask", "--mask-recording"], True, True),
    ],
)
def test_agent_run_flags_independently_mask_tree_and_image(
    monkeypatch, connection, tmp_path, flags, screen_mask, recording_mask
):
    from io import BytesIO

    from mobilerun.core.credentials import DictCredentials
    from PIL import Image

    from mobilerun_agents.agent.operators import consumers

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = connection.driver
    driver.screenshot_bytes = image.getvalue()
    driver.ui_tree["a11y_tree"][0].update(
        text="private-password",
        contentDescription="password description",
        hint="password hint",
        isPassword=True,
    )
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "vault-value",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    values = ("private-password", "password description", "password hint", "vault-value")

    module = import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))
    monkeypatch.setattr(
        module,
        "AgentOperator",
        lambda **kw: AgentOperator(extensions=[DictCredentials({"login": "vault-value"})], **kw),
    )

    async def consume(config, workflow, folder, goal, output, max_steps, session, timeout, **_):
        step = await session.observe(screenshot=True)
        live = session.screen.current(step)
        assert live is not None
        for value in values:
            assert (value in step.ui.model_dump_json()) is not screen_mask
        with Image.open(BytesIO(live.render_screenshot(normalized=True))) as pixels:
            expected = (0, 0, 0) if screen_mask else (255, 255, 255)
            pixels = pixels.convert("RGB")
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == expected
        await session.device.tap(50, 50)
        return ExecutionResult(success=True, device="fake")

    monkeypatch.setattr(consumers, "_consume", consume)
    result = CliRunner().invoke(run, ["goal", "serial", "--full-evidence", *flags])
    assert result.exit_code == 0, (result.output, result.exception)
    screens = list(tmp_path.glob("*/screens/1.*.json"))
    assert len(screens) == 2
    for screen in screens:
        for value in values:
            assert (value in screen.read_text()) is not recording_mask
        with Image.open(screen.with_suffix(".png")) as pixels:
            expected = (0, 0, 0) if recording_mask else (255, 255, 255)
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == expected


def test_unknown_setup_reports_error_after_device_connects(connection):
    result = CliRunner().invoke(run, ["goal", "serial", "--setup", "missing"])
    assert result.exit_code == 1 and "Unknown setup 'missing'" in result.output
    connection.connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )


def test_run_loads_device_and_agent_config_separately(monkeypatch, connection, tmp_path):
    module = import_module("mobilerun_agents.cli.agent.run")
    device_config = tmp_path / "config.yaml"
    device_config.write_text("device: {serial: configured-device}\n")
    agent_config = tmp_path / "agents.yaml"
    agent_config.write_text("agent: {max_steps: 23}\n")

    async def build(*args):
        assert ConfigLoader.load().agent.max_steps == 23
        return Mock(planner=None)

    monkeypatch.delenv("ANDROID_SERIAL", raising=False)
    monkeypatch.setattr(module, "build_setup", build)
    monkeypatch.setattr(AgentOperator, "do", AsyncMock(return_value=Mock(success=True)))

    result = CliRunner().invoke(
        run, ["goal", "--config", str(device_config), "--agent-config", str(agent_config)]
    )

    assert result.exit_code == 0, result.exception
    connection.connect.assert_awaited_once_with(
        "configured-device", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )


def test_goal_prompt_runs_after_device_picker_on_command_loop(monkeypatch, connection):
    module = import_module("mobilerun_agents.cli.agent.run")
    events = []

    def entry(serial):
        return SimpleNamespace(
            info=lambda: DeviceDescriptor(serial, "local-android-adb", "android", state="device")
        )

    async def pick(label, choices):
        events.append((label, asyncio.get_running_loop()))
        return choices[1].value

    async def prompt(label):
        connection.connect.assert_awaited_once()
        assert connection.connect.await_args.args == ("second",)
        events.append((label, asyncio.get_running_loop()))
        return "read settings"

    async def build(*args):
        events.append(("validate", asyncio.get_running_loop()))
        return Mock(planner=None)

    async def do(operator, device, goal, *, max_steps):
        assert device is connection.device
        assert goal == "read settings"
        events.append(("run", asyncio.get_running_loop()))
        return ExecutionResult(success=True, answer="done", device="memory")

    monkeypatch.delenv("ANDROID_SERIAL", raising=False)
    monkeypatch.setattr(device_cli, "is_interactive", lambda: True)
    monkeypatch.setattr(LoginStore, "resolve_api_key", lambda self: None)
    monkeypatch.setattr(connection_cli, "select_prompt_async", pick)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "text_prompt_async", prompt)
    connection.list_devices.return_value = [entry("first"), entry("second")]
    monkeypatch.setattr(module, "build_setup", build)
    monkeypatch.setattr(AgentOperator, "do", do)

    result = CliRunner().invoke(run, [])

    assert result.exit_code == 0, result.exception
    loop = events[0][1]
    assert events == [("Select a device", loop), ("goal", loop), ("validate", loop), ("run", loop)]
    assert loop.is_closed()


@pytest.mark.parametrize("approve", [False, True])
def test_device_mutation_uses_core_cli_approval(monkeypatch, connection, approve):
    module = import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))

    async def do(operator, device, goal, *, max_steps):
        await device.uninstall_app("example.app")
        return ExecutionResult(success=True, answer="done", device="memory")

    monkeypatch.setattr(AgentOperator, "do", do)

    flags = ["--yes"] if approve else []
    result = CliRunner().invoke(run, ["remove test app", "serial", *flags])

    if approve:
        assert result.exit_code == 0, result.exception
        assert connection.driver.calls == [("uninstall_app", ("example.app",), {})]
    else:
        assert result.exit_code == 1
        assert isinstance(result.exception, HitlDenied)
        assert "pass --yes" in str(result.exception)
        assert not connection.driver.calls


@pytest.mark.parametrize("name", [None, "fast", "deep", "jev-only"])
def test_run_selects_setup_and_overrides_vision_without_writing(monkeypatch, name, connection):
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    path = ConfigLoader.get_user_config_path()
    path.parent.mkdir(parents=True)
    path.write_text(
        "profiles:\n"
        "  luna: {provider: ollama, model: local, vision: off}\n"
        "  sol: {provider: ollama, model: planner}\n"
        "  decision: {provider: typesafe, vision: on}\n"
        "setups:\n"
        "  fast: {selector: luna}\n"
        "  deep: {planner: sol, executor: decision, delegate: luna}\n"
        "  jev-only: {selector: decision}\n"
        "default_setup: fast\n"
    )
    saved = path.read_bytes()
    calls = []
    build = AsyncMock(return_value=MockLLM())
    monkeypatch.setattr(loader, "build_llm", build)

    async def do(operator, device, goal, **options):
        calls.append((operator, device, goal, options))
        return ExecutionResult(success=True, answer="finished", device="memory")

    monkeypatch.setattr(AgentOperator, "do", do)
    monkeypatch.setattr(PlanningOperator, "do", do)
    setup_args = [] if name is None else ["--setup", name]
    result = CliRunner().invoke(
        run, ["count things", "emulator-5554", *setup_args, "--vision", "only", "--steps", "2"]
    )
    assert result.exit_code == 0, result.output
    [(op, device, goal, options)] = calls
    assert device is connection.device and goal == "count things" and options["max_steps"] == 2
    if name == "deep":
        assert type(op) is PlanningOperator and type(op._executor) is DelegatingSelector
        assert op._planner.llm is build.return_value
        assert op._executor.primary.vision == op._executor.delegate.vision == "only"
        assert [call.args[1] for call in build.await_args_list] == ["planner", "local"]
    else:
        expected = DecisionSelector if name == "jev-only" else LlamaIndexLLMSelector
        assert type(op) is AgentOperator and type(op._selector) is expected
        assert op._selector.vision == "only"
    assert path.read_bytes() == saved
