import asyncio
from unittest.mock import AsyncMock

import pytest
from llama_index.core.llms import ChatMessage, ChatResponse
from mobilerun.models.screen import ScreenView

from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.agent.action_selector.llm.calls import InvalidResponse
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import fake_device


def _turn(goal="Test"):
    device = fake_device()
    registry = ToolRegistry.from_tools(device, (), ToolsConfig(), native_names={"wait"})
    return Turn(goal, device=device, registry=registry, snapshot=StepSnapshot(ui=ScreenView()))


def test_invalid_reply_returns_safe_signal_for_workflow_repair():
    reply = ChatResponse(
        message=ChatMessage(role="assistant", content='<function_calls><invoke name="wait">'),
        additional_kwargs={"usage": {"input_tokens": 10}},
    )

    class Chat(LLMSelector):
        _achat = AsyncMock(return_value=reply)

    from mobilerun_agents import tool
    from mobilerun_agents.agent.tools.registry import ToolRegistry
    from mobilerun_agents.config.user_config import ToolsConfig

    @tool(sensitive_parameters=frozenset({"text"}))
    async def private_text(text: str) -> None:
        """Use a secret."""

    turn = _turn(goal="Wait")
    turn.registry = ToolRegistry.from_tools(turn.device, [private_text], ToolsConfig())
    chat = Chat()
    with pytest.raises(InvalidResponse) as error:
        asyncio.run(turn.select(chat))
    chat._achat.assert_awaited_once()
    assert chat._achat.await_args.kwargs["log_response"] is False
    assert "<invoke" not in str(error.value)
