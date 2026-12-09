import asyncio
from contextlib import asynccontextmanager
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from llama_index.core.llms import MockLLM
from mobilerun.cli.base import safety
from mobilerun.core.extensions import Extension, function
from mobilerun.core.runs import observation_fingerprint
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncAdbAndroidDevice, HitlDenied

from mobilerun_agents import AgentOperator
from mobilerun_agents.agent.action_selector import ActionSelector, loader
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.cli.macro_agent.group import macro_agent
from mobilerun_agents.cli.macro_agent.replay import replay_handoff
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig as AgentConfig
from mobilerun_agents.config.user_config import ToolsConfig
from mobilerun_agents.macro_agent import MacroAgentOperator
from tests.unit.device_fixtures import FakeDriver, fake_device

base_replay_module = import_module("mobilerun.macro.cli.replay")


@pytest.fixture
def no_replay_client(monkeypatch):
    def fail(**kwargs):
        pytest.fail("device client opened")

    monkeypatch.setattr(base_replay_module, "open_client", fail)


def wait(seconds, *, schema_version=2):
    return {
        "schema_version": schema_version,
        "i": 1,
        "action": "wait",
        "args": {"seconds": seconds},
    }


@pytest.mark.parametrize("folder", [True, False])
def test_replay_dispatches_path_target_and_model(write_macro, monkeypatch, folder):
    module = import_module("mobilerun_agents.cli.macro_agent.replay")
    run = Mock()
    monkeypatch.setattr(module, "run_replay", run)
    pinned = write_macro([wait(0)])
    path = pinned.parent if folder else pinned
    result = CliRunner().invoke(
        macro_agent,
        ["replay", str(path), "emulator-5554", "--provider", "openai", "--model", "mock"],
    )
    assert result.exit_code == 0, result.exception
    assert run.call_args.args == (MacroAgentOperator,)
    options = run.call_args.kwargs
    assert options["path"] == str(pinned)
    assert options["target"] == "emulator-5554"
    config = options["config"]
    profile = config.profiles["recovery"]
    assert (profile.provider, profile.model) == ("openai", "mock")


def test_missing_model_rejected_before_replay(write_macro):
    path = write_macro([wait(0)])
    result = CliRunner().invoke(
        macro_agent, ["replay", str(path), "--dry-run", "--provider", "openai"]
    )
    assert result.exit_code == 2 and "both --provider and --model" in result.output


def test_dry_run_does_not_pass_a_gate(write_macro, monkeypatch):
    module = import_module("mobilerun_agents.cli.macro_agent.replay")
    run = Mock(wraps=module.run_replay)
    monkeypatch.setattr(module, "run_replay", run)
    result = CliRunner().invoke(macro_agent, ["replay", str(write_macro([wait(0)])), "--dry-run"])
    assert result.exit_code == 0, result.exception
    run.assert_called_once()
    assert "hitl_gate" not in run.call_args.kwargs
    assert "indexed_tap_approval" not in run.call_args.kwargs


@pytest.mark.parametrize("yes", [False, True])
@pytest.mark.parametrize(
    ("vision", "exclude", "allowed"),
    [("on", [], True), ("on", ["tap_element"], False), ("only", [], False), (None, [], False)],
)
def test_mismatch_repair_only_approves_offered_indexed_taps_during_handoff(
    write_macro, monkeypatch, yes, vision, exclude, allowed
):
    repair_selector = (
        Mock(spec=ActionSelector)
        if vision is None
        else LlamaIndexLLMSelector(MockLLM(), vision=vision)
    )
    monkeypatch.setattr(
        loader, "build_setup", AsyncMock(return_value=loader.SetupSpec(selector=repair_selector))
    )
    module = import_module("mobilerun_agents.cli.macro_agent.replay")
    monkeypatch.setattr(
        module, "load_config", lambda: AgentConfig(tools=ToolsConfig(exclude=exclude))
    )

    class TreeDriver(FakeDriver):
        # Model an already connected ADB driver; no connection is opened.
        _connected = True

        async def tap(self, x, y):
            await super().tap(x, y)
            self.ui_tree["phone_state"]["packageName"] = "example.ready"

        async def pull_file(self, path):
            pytest.fail("The repair must not access files on the fake device")

    driver = TreeDriver(device_id="replay")
    driver.supported.add("pull_file")
    other_driver = TreeDriver(device_id="other")
    events = []

    async def indexed_tap(device):
        target = (await device.observe()).elements[0]
        return await device.tap_element(target)

    @asynccontextmanager
    async def open_fake(*, base_url, hitl_gate):
        async with AsyncAdbAndroidDevice.from_driver(
            driver, platform_hint="android", hitl_gate=hitl_gate
        ) as selected:
            async with fake_device(driver=other_driver, hitl_gate=hitl_gate) as other:
                with pytest.raises(HitlDenied, match="tap_element"):
                    await indexed_tap(selected)
                events.append("before")

                async def do(agent, device, prompt, **kwargs):
                    assert device is selected
                    with pytest.raises(HitlDenied, match="tap_element"):
                        await indexed_tap(other)
                    with pytest.raises(HitlDenied, match="uninstall_app"):
                        await device.uninstall_app("example.app")
                    with pytest.raises(HitlDenied, match="delete_file"):
                        await device.delete_file("/sdcard/Download/example.txt")
                    if allowed:
                        assert await indexed_tap(device) == (20, 30)
                    else:
                        with pytest.raises(HitlDenied, match="tap_element"):
                            await indexed_tap(device)
                        await device.tap(5, 5)
                    events.append("repair")
                    return ExecutionResult(success=True, device="replay", steps=1)

                monkeypatch.setattr(AgentOperator, "do", do)
                yield SimpleNamespace(
                    connect=AsyncMock(return_value=selected),
                    local=SimpleNamespace(ensure_portal_ready=AsyncMock()),
                )
                with pytest.raises(HitlDenied, match="tap_element"):
                    await indexed_tap(selected)
                events.append("after")

    monkeypatch.setattr(base_replay_module, "open_client", open_fake)

    async def ready_fingerprint():
        ready_driver = TreeDriver()
        ready_driver.ui_tree["phone_state"]["packageName"] = "example.ready"
        async with fake_device(driver=ready_driver) as ready:
            return observation_fingerprint(await ready.observe()).model_dump(mode="json")

    after = asyncio.run(ready_fingerprint())
    path = write_macro(
        [
            {
                "schema_version": 2,
                "i": 1,
                "action": "tap",
                "args": {"x": 5, "y": 5},
                "before": {"app": "example.mismatch", "activity": None, "elements": []},
                "after": after,
            },
        ]
    )
    result = CliRunner().invoke(
        macro_agent,
        [
            "replay",
            str(path),
            "replay",
            "--delay",
            "0",
            "--state-timeout",
            "0",
            *(["--yes"] if yes else []),
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert events == ["before", "repair", "after"]
    assert [call for call in driver.calls if call[0] == "tap"] == [
        ("tap", (20, 30) if allowed else (5, 5), {})
    ]
    assert all(call[0] == "get_ui_tree" for call in other_driver.calls)


@pytest.mark.parametrize("target", ["name", "folder", "file"])
def test_dry_run_resolves_latest_numeric_or_pinned_version(write_macro, target):
    pinned = write_macro([wait(0)])
    for version in (9, 10):
        write_macro([wait(version)], version)
    value = {"name": "inbox", "folder": str(pinned.parent), "file": str(pinned)}[target]
    result = CliRunner().invoke(macro_agent, ["replay", value, "--dry-run"])
    assert result.exit_code == 0, result.exception
    assert result.output == f"1: wait seconds={0 if target == 'file' else 10}\n"


@pytest.mark.parametrize("dry_run", [True, False])
def test_invalid_agent_config_only_blocks_live_replay(write_macro, no_replay_client, dry_run):
    config = ConfigLoader.get_user_config_path()
    config.parent.mkdir(parents=True)
    config.write_text("profiles: [", encoding="utf-8")
    macro = write_macro([wait(0)])

    args = [str(macro), "--dry-run"] if dry_run else [str(macro), "emulator-5554"]
    result = CliRunner().invoke(macro_agent, ["replay", *args])

    if dry_run:
        assert result.exit_code == 0, result.exception
        assert result.output == "1: wait seconds=0\n"
    else:
        assert result.exit_code == 1
        assert result.output == "Error: Invalid agents.yaml syntax\n"


def test_direct_agent_replay_preflights_commerce_before_opening(
    write_macro, monkeypatch, no_replay_client
):
    module = import_module("mobilerun.macro.cli.replay")
    path = write_macro(
        [
            {
                "schema_version": 2,
                "i": 1,
                "action": "extension_call",
                "args": {"name": "sms.send", "arguments": {}},
            }
        ]
    )
    confirmations = []

    async def reject(label, *, yes):
        confirmations.append((label, yes))
        raise RuntimeError("not authorized")

    monkeypatch.setattr(module, "confirm_paid_action", reject)
    result = CliRunner().invoke(macro_agent, ["replay", str(path), "emulator-5554"])
    assert str(result.exception) == "not authorized"
    assert confirmations == [("Send 1 SMS", False)]


@pytest.fixture
def sms_replay(write_macro, monkeypatch):
    messages, opened = [], []

    class Outbox(Extension):
        @function
        async def send(self, to: str, text: str) -> None:
            """Record an offline message."""
            messages.append((to, text))

    @asynccontextmanager
    async def open_fake(*, base_url, hitl_gate):
        async with fake_device(hitl_gate=hitl_gate) as device:

            async def connect(identifier, **options):
                opened.append(identifier)
                assert not await hitl_gate("device.delete_file", {"device_id": identifier})
                return device

            yield SimpleNamespace(
                connect=connect,
                local=SimpleNamespace(ensure_portal_ready=AsyncMock()),
            )

    monkeypatch.setattr(base_replay_module, "open_client", open_fake)
    path = write_macro(
        [
            {
                "schema_version": 2,
                "i": 1,
                "action": "extension_call",
                "args": {
                    "name": "sms.send",
                    "arguments": {"to": "+15550100000", "text": "offline"},
                },
            }
        ]
    )
    return path, messages, opened, Outbox(name="sms")


def test_agent_cli_confirms_once_before_replaying_sms(sms_replay, monkeypatch):
    path, messages, opened, service = sms_replay
    module = import_module("mobilerun_agents.cli.macro_agent.replay")
    base_replay = module.run_replay

    def with_sms(operator_type, **options):
        options["extensions"] = (service,)
        base_replay(operator_type, **options)

    monkeypatch.setattr(module, "run_replay", with_sms)
    monkeypatch.setitem(
        base_replay_module.confirm_paid_action.__globals__, "can_prompt", lambda _stream: True
    )

    async def accept(message, *, default):
        assert opened == []
        return True

    confirm = AsyncMock(side_effect=accept)
    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    result = CliRunner().invoke(macro_agent, ["replay", str(path), "emulator-5554"])

    assert result.exit_code == 0, result.output
    confirm.assert_awaited_once()
    assert confirm.await_args.args[0].startswith("Send 1 SMS")
    assert confirm.await_args.args[0].endswith("(charges may apply)?")
    assert confirm.await_args.kwargs == {"default": False}
    assert messages == [("+15550100000", "offline")]


def test_python_handoff_forwards_explicit_sms_consent(sms_replay, monkeypatch):
    path, messages, opened, service = sms_replay
    from mobilerun.errors.base import MobilerunError

    monkeypatch.setitem(
        base_replay_module.confirm_paid_action.__globals__, "can_prompt", lambda _stream: False
    )
    options = dict(
        path=str(path),
        target="emulator-5554",
        delay=0,
        start_from=1,
        max_steps=None,
        debug=False,
        dry_run=False,
        state_timeout=0,
        state_threshold=0.85,
        config_path=None,
        extensions=(service,),
    )

    with pytest.raises(MobilerunError, match="pass --yes"):
        replay_handoff(None, None, **options)
    assert opened == []

    replay_handoff(None, None, yes=True, **options)
    assert opened == ["emulator-5554"]
    assert messages == [("+15550100000", "offline")]


def test_schema_one_requires_rerecording_before_open(write_macro, no_replay_client):
    path = write_macro([wait(0, schema_version=1)])
    result = CliRunner().invoke(macro_agent, ["replay", str(path), "--dry-run"])
    assert result.exit_code != 0
    assert "recorded with an older Mobilerun; re-record it" in f"{result.output}{result.exception}"
