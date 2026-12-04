import logging
from typing import Literal

import pytest
from mobilerun.utils.redaction import secret_scope
from mobilerun_core import AsyncDevice
from pydantic import BaseModel, ValidationError
from workflows import Context

from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.tools.models.results import Completion
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.state import AgentState
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import execute_tool, fake_device


def test_sensitive_argument_schema_omits_literal_values():
    @tool(sensitive_parameters=frozenset({"value"}))
    async def store(value: Literal["fixture-secret-constraint"]) -> None:
        """Store a protected value."""

    registry = ToolRegistry.from_tools(fake_device(), (store,), ToolsConfig(), native_names=())
    assert "fixture-secret-constraint" not in registry.by_name["store"].metadata.fn_schema_str


@pytest.mark.anyio
async def test_context_tool_injects_resources_and_rejects_forged_arguments():
    async with fake_device() as phone:

        @tool
        async def label(text: str, device: AsyncDevice, workflow: Context[AgentState]) -> str:
            """Label the connected phone."""
            assert device is phone
            return f"{text}: {(await workflow.store.get_state()).goal}"

        registry = ToolRegistry.from_tools(phone, (label,), ToolsConfig(), native_names=())
        turn = Turn(goal="bench", device=phone, registry=registry)
        assert set(registry.by_name["label"].metadata.get_parameters_dict()["properties"]) == {
            "text"
        }
        assert await execute_tool(turn, "label", text="sample") == "sample: bench"
        with pytest.raises(ValidationError):
            await execute_tool(turn, "label", text="sample", device="pretender")


@pytest.mark.anyio
async def test_derived_registry_shares_run_only_redactor(caplog):
    logger = logging.getLogger(__name__)

    @tool(sensitive_parameters=frozenset({"text"}))
    async def label(text: str) -> str:
        """Store a sensitive label."""
        logger.warning("Inside: %s", text)
        return text

    async with fake_device() as phone:
        parent = ToolRegistry.from_tools(phone, (), ToolsConfig(), native_names=())
        derived = parent.with_tools((label,))
        turn = Turn(device=phone, registry=derived)
        marker = "fixture-sensitive-label"
        assert await execute_tool(turn, "label", text=marker) == "***"
        assert parent.sensitive_seen and "label" not in parent.by_name
        with secret_scope(redactor=parent.redactor):
            logger.warning("Later: %s", marker)
        assert caplog.messages == ["Inside: ***", "Later: ***"]


@pytest.mark.anyio
async def test_completion_projects_typed_output_and_retains_typed_result():
    class Result(BaseModel):
        count: int

    async with fake_device() as phone:
        registry = ToolRegistry.from_tools(phone, (), ToolsConfig(), Result, native_names=())
        turn = Turn(device=phone, registry=registry)
        properties = registry.by_name["complete"].metadata.get_parameters_dict()["properties"]
        assert properties["output"]["properties"]["count"]["type"] == "integer"
        assert await execute_tool(
            turn, "complete", success=True, message=None, output={"count": 2}
        ) == Completion(True, None, {"count": 2})
