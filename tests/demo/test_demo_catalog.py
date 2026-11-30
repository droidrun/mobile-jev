"""Exercise the installed operators through the demo runner, offline."""

import asyncio
import json
import runpy
import socket
from dataclasses import replace
from pathlib import Path

import pytest
from llama_index.core.base.llms.types import ImageBlock, ToolCallBlock
from llama_index.core.llms import ChatMessage, ChatResponse, MockLLM
from mobilerun.core.extensions import function
from mobilerun.core.mailbox import Mailbox
from mobilerun.core.phone_number import PhoneNumber
from mobilerun_core import AsyncMobilerun
from pydantic import PrivateAttr

from mobilerun_agents.agent.action_selector.decision_model.base import Decision
from mobilerun_agents.agent.action_selector.llm import llama_index
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import FakeDriver, fake_device

SCRIPT = Path(__file__).with_name("demo.py")
CASES = {
    "llm": "answer=Battery at 80%",
    "llm_vision": "only: success=True",
    "jev": "answer=Jev finished",
    "jev_exclude": "answer=Jev finished",
    "delegation": "answer=Battery at 80%",
    "planner_llm": "answer=Battery at 80%",
    "planner_jev": "answer=No reliable action",
    "planner_delegation": "answer=Battery at 80%",
    "vault_login": "success=True steps=2",
    "phone_number": "not found; steps=2",
    "mailbox": "found; steps=2",
    "structured": '{"level":80,"charging":false}',
    "custom_tool": "answer=Battery at 80%",
    "macro": "replayed 1 action(s)",
    "inspect_run": "skipped: no saved run yet",
    "compare_models": "Compared 2 model(s).",
    "compare_setups": "Compared 4 setup(s).",
}


@pytest.fixture
def demo(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("demo attempted a real network connection")

    monkeypatch.setattr(socket.socket, "connect", denied)
    main = runpy.run_path(str(SCRIPT))["main"]
    return main.__globals__


def test_edit_block_is_preserved(demo):
    expected = {
        "DEVICE": "YOUR_CLOUD_DEVICE_ID",
        "CLOUD": True,
        "RUN": ["planner_delegation"],
        "DEBUG": True,
        "MAX_STEPS": 60,
        "TIMEOUT": 300,
        "MODELS": {
            "openai": "gpt-6-luna",
            "anthropic": "claude-sonnet-5",
            "gemini": "gemini-3.8-flash",
        },
        "COMPARE": ["openai", "anthropic"],
        "DEFAULT": "openai",
        "PLANNER": ("openai", "gpt-6-luna"),
        "EXECUTOR": ("openai", "gpt-6-luna"),
        "VISION_MODEL": ("openai", "gpt-6-luna"),
        "JEV_VISION": "off",
        "JEV_MIN_CONFIDENCE": 0.0,
        "GOAL": "Check the cheapest prices of Amazon and eBay prices for the game gta 6.",
        "EASY_GOAL": "Open Settings and tell me the battery level.",
        "CREDENTIAL_SOURCE": "local",
        "CREDENTIAL_NAME": "demo-login",
        "CREDENTIAL_PACKAGE": "com.android.chrome",
        "CREDENTIAL_PASSWORD": "test-password-123",
        "CREDENTIAL_GOAL": (
            "Open Chrome, tap the search bar, then use the vault's type-secret tool to type the password "
            "of the saved credential {name} into it. Don't press enter. Report whether the field is filled."
        ),
        "PHONE_NUMBER_ID": None,
        "PHONE_NUMBER_GOAL": (
            "Read the attached phone number and use sms.messages to check the latest inbound SMS "
            "for a verification code. Report whether you found a code, not the code itself."
        ),
    }
    assert {name: demo[name] for name in expected} == expected


def test_catalog_names(demo):
    assert list(demo["DEMOS"]) == list(CASES)


def test_unknown_run_errors_before_connecting(demo, monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("opened a device for an unknown example")

    monkeypatch.setitem(demo, "AsyncMobilerun", unexpected)
    monkeypatch.setitem(demo, "RUN", ["llm", "typo"])
    with pytest.raises(ValueError, match="Unknown RUN.*typo.*llm"):
        asyncio.run(demo["main"]())


class DemoDriver(FakeDriver):
    def __init__(self, expected_text=None):
        super().__init__(
            supported={
                "press_button",
                "stop_app",
                "tap",
                "input_text",
                "get_ui_tree",
                "screenshot",
            },
        )
        self.ui_tree["phone_state"]["packageName"] = "com.android.chrome"
        self.expected_text = expected_text

    async def stop_app(self, app_id):
        self.calls.append(("stop_app", (app_id,), {}))

    async def input_text(self, text, **kwargs):
        if text != self.expected_text:
            pytest.fail("demo typed unexpected text")
        return await super().input_text(text, **kwargs)


class Replies(MockLLM):
    _calls = PrivateAttr(default_factory=list)
    _history = PrivateAttr()

    async def achat(self, messages, tools, **kwargs):
        names = {tool.metadata.get_name() for tool in tools}
        prompt = " ".join(message.content or "" for message in messages)
        self._history.append(
            (
                prompt,
                names,
                any(
                    isinstance(block, ImageBlock)
                    for message in messages
                    for block in message.blocks
                ),
            )
        )
        tool = "complete"
        args = {"success": True, "message": "Battery at 80%"}
        if "set_plan" in names and not self._calls:
            tool, args = "set_plan", {"subgoals": ["Read battery"]}
        elif "Failure reason: abstained" in prompt and "set_plan" in names:
            args = {"success": False, "message": "No reliable action"}
        elif not self._calls:
            vault_tools = sorted(name for name in names if name.startswith("vault__type_secret_"))
            for name, arguments in (
                ("note", {"text": "80%"}),
                *((name, {}) for name in vault_tools),
                ("sms__messages", {}),
                ("email__wait_for_code", {"timeout": 1}),
                ("key", {"name_or_code": "back"}),
            ):
                if name in names:
                    tool, args = name, arguments
                    break
        if tool == "complete" and "charging" in prompt:
            args["output"] = {"level": 80, "charging": False}
        if tool == "complete" and "email__wait_for_code" in names:
            args.update(message="314159", output={"found": True})
        if tool == "complete" and "sms__messages" in names:
            args.update(message="synthetic private SMS body", output={"found": False})
        self._calls.append(tool)
        return ChatResponse(
            message=ChatMessage(
                role="assistant",
                blocks=[
                    ToolCallBlock(
                        tool_name=tool, tool_kwargs=args, tool_call_id=f"call-{len(self._calls)}"
                    )
                ],
            )
        )

    async def astream_chat(self, messages, **kwargs):
        async def chunks():
            yield await self.achat(messages, **kwargs)

        return chunks()


class FakeSMS(PhoneNumber):
    id = "fake-number"
    phone_number = None
    device_id = None

    def __init__(self, expected_device):
        super().__init__()
        self.expected_device = expected_device
        self.events = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.events.append("close")
        self.device_id = None
        await self.close()

    async def attach(self, device, *, replace=False):
        assert device is self.expected_device and not replace
        self.device_id = device.device_id
        self.events.append("attach")

    @function
    async def messages(self) -> list[str]:
        """Read synthetic messages."""
        assert self.device_id is not None
        self.events.append("messages")
        return []

    async def send(self, to, text):
        pytest.fail("demo sent a text")

    async def wait_for_code(self, **kwargs):
        pytest.fail("SMS demo must read message history")


class FakeMail(Mailbox):
    address = "fixture@example.test"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    @function
    async def wait_for_code(self, timeout: float = 60) -> str:
        """Read a synthetic verification code."""
        return "314159"


@pytest.mark.parametrize("name", CASES)
def test_catalog_runs_with_fakes(
    demo, monkeypatch, tmp_path, capsys, name, isolate_device_discovery
):
    driver = DemoDriver(expected_text=demo["CREDENTIAL_PASSWORD"])
    phone, history, decisions = fake_device(driver=driver), [], []
    number = FakeSMS(phone)
    config = MobileConfig()
    config.analytics.enabled = config.tracing.enabled = config.agent.streaming = False
    verification = name in {"phone_number", "mailbox"}
    config.recording.enabled = not verification
    monkeypatch.setitem(demo, "DEBUG", verification)
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "0")
    monkeypatch.setattr(
        llama_index, "adapter_capabilities", lambda _: Capabilities(tool_call_format="responses")
    )

    async def build_llm(provider, model):
        llm = Replies()
        llm._history = history
        return llm

    class Jev:
        max_options = None
        locates_points = False

        async def decide(self, request):
            options = [option.action.name for option in request.options]
            decisions.append(options)
            return Decision(
                option_index=(
                    options.index("delegate")
                    if "delegate" in options
                    else options.index("complete")
                ),
                confidence=0.2 if name == "planner_jev" else 0.95,
                message="Jev finished",
            )

    def existing_number(resource_id):
        assert resource_id == "fake-number"
        return number

    def existing_mailbox(resource_id):
        assert resource_id == "fake-mailbox"
        return FakeMail()

    async def connect(owner, device_id, *, backend):
        assert device_id == demo["DEVICE"] and backend == "cloud"
        return phone

    info = replace(phone.info(), backend="cloud")
    monkeypatch.setattr(AsyncMobilerun, "connect", connect)
    monkeypatch.setattr(phone, "info", lambda: info)

    for key, value in {
        "build_llm": build_llm,
        "TypeSafeDecisionModel": Jev,
        "CloudPhoneNumber": existing_number,
        "CloudMailbox": existing_mailbox,
        "PHONE_NUMBER_ID": "fake-number",
        "MAILBOX_ID": "fake-mailbox",
        "RUN": ["llm", name] if name == "macro" else [name],
        "JEV_MIN_CONFIDENCE": 0.7,
    }.items():
        monkeypatch.setitem(demo, key, value)

    def surface_error(fn):
        async def run(device):
            try:
                return await fn(device)
            except Exception as error:
                pytest.fail(f"{fn.__name__}: {error!r}")

        return run

    monkeypatch.setitem(
        demo, "DEMOS", {key: surface_error(fn) for key, fn in demo["DEMOS"].items()}
    )
    with ConfigLoader.override(config):

        async def run():
            async with phone:
                await demo["main"]()

        asyncio.run(run())

    captured = capsys.readouterr()
    out = captured.out
    assert f"=== {name} ===" in out and CASES[name] in out
    assert number.events == (["attach", "messages", "close"] if name == "phone_number" else [])
    assert demo["CREDENTIAL_PASSWORD"] not in out and "314159" not in out
    if verification:
        assert out.strip().splitlines() == [f"=== {name} ===", CASES[name]]
        assert "314159" not in captured.err and "synthetic private SMS body" not in captured.err
        assert not (tmp_path / "runs").exists() and not (tmp_path / "macros").exists()
    if name in {"llm", "llm_vision"}:
        assert {image for _, _, image in history} == ({False} if name == "llm" else {True})
    if name in {"jev", "jev_exclude"}:
        assert not history
    if name == "planner_jev":
        assert len(decisions) == 1
    if name == "jev_exclude":
        assert decisions and all(
            not any(tool.startswith("key") for tool in options) for options in decisions
        )
    if name in {"delegation", "planner_delegation"}:
        assert any("delegate" in options for options in decisions)
    if name == "macro":
        assert driver.calls.count(("press_button", ("back",), {})) == 2
    if name == "vault_login":
        assert [args for verb, args, _ in driver.calls if verb == "input_text"] == [("[redacted]",)]
    if name == "phone_number":
        assert all("sms__messages" in names and "sms__send" not in names for _, names, _ in history)
    if name in {"compare_models", "compare_setups"}:
        assert out.count("\tTrue\t") == (2 if name == "compare_models" else 4)
    if name == "custom_tool":
        run_dir = next((tmp_path / "runs").glob("*"))
        assert json.loads((run_dir / "run.json").read_text())["status"] == "succeeded"
        assert {"kind": "tool", "text": "note", "step_ids": []} in json.loads(
            (run_dir / "agent.json").read_text()
        )
        assert (run_dir / "steps.jsonl").is_file()


def test_reset_stops_foreground_before_home(demo):
    driver = DemoDriver()

    async def run():
        async with fake_device(driver=driver) as phone:
            await demo["reset_phone"](phone)

    asyncio.run(run())
    assert [(verb, args) for verb, args, _ in driver.calls if verb != "get_ui_tree"] == [
        ("stop_app", ("com.android.chrome",)),
        ("press_button", ("home",)),
    ]
