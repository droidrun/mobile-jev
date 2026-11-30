"""Run the eBay agent-to-macro demo offline with a scripted model and a fake phone."""

import asyncio
import runpy
import socket
from pathlib import Path

import pytest
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, ChatResponse, MockLLM

from mobilerun_agents.agent.action_selector.llm import llama_index
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import _DEFAULT_VERBS, FakeDriver, fake_device

SCRIPT = Path(__file__).with_name("ebay_macro_demo.py")


class Phone(FakeDriver):
    """Fake phone that can also close apps, as the demo's reset does."""

    def __init__(self):
        super().__init__(supported=_DEFAULT_VERBS | {"stop_app"})

    async def stop_app(self, app_id):
        self._record("stop_app", app_id)


class Script(MockLLM):
    """Press Back once, then report a listing."""

    async def achat(self, messages, tools=None, **kwargs):
        names = {tool.metadata.get_name() for tool in tools or ()}
        calls = self.__dict__.setdefault("calls", [])
        if not calls and "key" in names:
            tool, args = "key", {"name_or_code": "back"}
        else:
            tool, args = "complete", {"success": True, "message": "Switch OLED, $299"}
        calls.append(tool)
        block = ToolCallBlock(tool_name=tool, tool_kwargs=args, tool_call_id=f"c{len(calls)}")
        return ChatResponse(message=ChatMessage(role="assistant", blocks=[block]))

    async def astream_chat(self, messages, **kwargs):
        async def chunks():
            yield await self.achat(messages, **kwargs)

        return chunks()


@pytest.fixture
def demo(monkeypatch, tmp_path):
    def denied(*args, **kwargs):
        pytest.fail("demo attempted a real network connection")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "0")
    monkeypatch.setattr(
        llama_index, "adapter_capabilities", lambda _: Capabilities(tool_call_format="responses")
    )
    namespace = runpy.run_path(str(SCRIPT))["main"].__globals__

    async def build_llm(provider, model):
        assert (provider, model) == (namespace["PROVIDER"], namespace["MODEL"])
        return Script()

    monkeypatch.setitem(namespace, "build_llm", build_llm)
    return namespace


def test_agent_run_becomes_a_macro_that_replays(demo, capsys, isolate_device_discovery):
    driver = Phone()
    config = MobileConfig()
    config.analytics.enabled = config.tracing.enabled = config.agent.streaming = False
    config.recording.enabled = True

    async def run():
        async with fake_device(driver=driver) as phone:
            await demo["main"](phone)

    with ConfigLoader.override(config):
        asyncio.run(run())

    back = ("press_button", ("back",), {})
    reset = [("stop_app", (demo["APP"],), {}), ("press_button", ("home",), {})]
    trace = [call for call in driver.calls if call[0] in {"press_button", "stop_app"}]
    assert trace == [back, *reset, back]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "1. Agent: Switch OLED, $299"
    assert lines[1].startswith("2. Macro with 1 action(s): ") and lines[1].endswith("v1.jsonl")
    assert lines[2:] == ["3. Reset the phone", "4. Replayed 1 action(s)"]


def test_unfinished_agent_run_stops_before_replay(demo, isolate_device_discovery):
    class GivesUp(Script):
        async def achat(self, messages, tools=None, **kwargs):
            block = ToolCallBlock(
                tool_name="complete",
                tool_kwargs={"success": False, "message": "No results"},
                tool_call_id="c1",
            )
            return ChatResponse(message=ChatMessage(role="assistant", blocks=[block]))

    async def build_llm(provider, model):
        return GivesUp()

    demo["build_llm"] = build_llm
    driver = Phone()
    config = MobileConfig()
    config.analytics.enabled = config.tracing.enabled = config.agent.streaming = False

    async def run():
        async with fake_device(driver=driver) as phone:
            await demo["main"](phone)

    with ConfigLoader.override(config), pytest.raises(Exception, match="No results"):
        asyncio.run(run())
    assert not any(call[0] == "stop_app" for call in driver.calls)
