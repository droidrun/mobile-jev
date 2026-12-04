import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun_core import AsyncMobilerun, CloudDeviceHandle

from mobilerun_agents.cli.agent import agent
from tests.unit.device_fixtures import fake_device


@pytest.fixture(autouse=True)
def configured_model(monkeypatch):
    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(
        module, "build_setup", AsyncMock(return_value=SimpleNamespace(planner=None, selector=None))
    )


def test_cloud_agent_runs_without_additional_consent(monkeypatch, isolate_device_discovery):
    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(selection.LoginStore, "resolve_api_key", lambda self: "test-key")
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    phone = fake_device()
    connect = AsyncMock(return_value=phone)
    run = AsyncMock(return_value=SimpleNamespace(success=True, error=None, answer="ok"))
    monkeypatch.setattr(AsyncMobilerun, "connect", connect)
    monkeypatch.setattr(module.AgentOperator, "do", run)
    result = CliRunner().invoke(agent, ["run", "goal", "phone-id", "--cloud"])
    assert result.exit_code == 0, result.output
    connect.assert_awaited_once_with("phone-id", backend="cloud")
    run.assert_awaited_once_with(phone, "goal", max_steps=None)
    prompt.assert_not_called()


def test_explicit_cloud_target_requires_login_before_attachment(monkeypatch):
    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(selection.LoginStore, "resolve_api_key", lambda self: None)
    operator = AsyncMock()
    monkeypatch.setattr(module.AgentOperator, "do", operator)
    result = CliRunner().invoke(agent, ["run", "goal", "phone-id", "--cloud"])
    assert result.exit_code == 1
    assert "Not logged in. Run `mobilerun account login`" in result.output
    operator.assert_not_called()


def test_local_agent_does_not_require_consent(monkeypatch, isolate_device_discovery):
    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    monkeypatch.setattr(selection.LoginStore, "resolve_api_key", lambda self: None)
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    events = []

    class FakeClient:
        def __init__(self, *, hitl_gate, **options):
            self.gate = hitl_gate
            self.local = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def connect(self, serial, **options):
            events.append(("connect", serial))
            return fake_device(hitl_gate=self.gate)

    monkeypatch.setattr(selection, "AsyncMobilerun", FakeClient)
    run = AsyncMock(return_value=SimpleNamespace(success=True, error=None, answer="ok"))
    monkeypatch.setattr(module.AgentOperator, "do", run)
    result = CliRunner().invoke(agent, ["run", "goal", "serial", "--android"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert events == [("connect", "serial")]
    run.assert_awaited_once()
    prompt.assert_not_awaited()


@pytest.mark.parametrize(
    ("flags", "interactive", "answer", "allowed"),
    [
        ([], False, False, False),
        ([], True, False, False),
        ([], True, True, True),
        (["--yes"], False, False, True),
        (["-y"], True, False, True),
    ],
    ids=["noninteractive-denial", "prompt-refused", "prompt-approved", "yes", "short-yes"],
)
def test_potentially_paid_cloud_resume_requires_consent(
    monkeypatch, flags, interactive, answer, allowed
):
    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompt = AsyncMock(return_value=answer)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    monkeypatch.setattr(selection.LoginStore, "resolve_api_key", lambda self: "test-key")
    resume = AsyncMock()
    sdk = SimpleNamespace(devices=SimpleNamespace(resume=resume))
    sdk.with_options = lambda **options: sdk
    cloud_handle = None

    class FakeClient:
        def __init__(self, *, hitl_gate, **options):
            self.gate = hitl_gate

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def connect(self, identifier, *, backend):
            assert backend == "cloud"
            nonlocal cloud_handle
            cloud_handle = CloudDeviceHandle(sdk, identifier, hitl_gate=self.gate)
            return fake_device(hitl_gate=self.gate)

    async def do(device, goal, **options):
        assert cloud_handle is not None
        await cloud_handle.resume()
        return SimpleNamespace(success=True)

    monkeypatch.setattr(selection, "AsyncMobilerun", FakeClient)
    monkeypatch.setattr(module.AgentOperator, "do", AsyncMock(side_effect=do))
    result = CliRunner().invoke(agent, ["run", "goal", "phone-id", "--cloud", *flags])

    assert result.exit_code == (0 if allowed else 1), (result.output, result.exception)
    if allowed:
        resume.assert_awaited_once_with("phone-id")
    else:
        resume.assert_not_awaited()
        assert ("not approved" if interactive else "pass --yes") in result.output
    if interactive and not flags:
        prompt.assert_awaited_once_with("Approve device resume (charges may apply)?", default=False)
    else:
        prompt.assert_not_awaited()
