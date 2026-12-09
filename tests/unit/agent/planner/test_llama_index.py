import base64
import json
import re

import pytest
from llama_index.core.base.llms.types import ImageBlock, ToolCallBlock
from llama_index.core.llms import ChatMessage, ChatResponse, MockLLM
from llama_index.core.memory import InsertMethod
from llama_index.core.utils import get_tokenizer
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.context import ContextItem
from mobilerun.models.screen import ModelGeometry, ScreenView
from mobilerun.utils.redaction import Redactor
from pydantic import PrivateAttr
from workflows import Context, Workflow, step
from workflows.context.serializers import JsonSerializer
from workflows.events import StartEvent, StopEvent

from mobilerun_agents.agent.action_selector.base import ActionSelector
from mobilerun_agents.agent.action_selector.llm.memory import LlamaIndexPromptMemory
from mobilerun_agents.agent.action_selector.llm.models import Capabilities
from mobilerun_agents.agent.memory.blocks.last_subgoal import LastSubgoalBlock
from mobilerun_agents.agent.memory.blocks.notes import NotesBlock
from mobilerun_agents.agent.memory.blocks.subgoals import SubgoalHistoryBlock
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.planner import Finish, LlamaIndexPlanner, Plan
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.core.state import PlanningState, SubgoalResult, TerminalStatus
from mobilerun_agents.agent.workflows.planning import PlanningWorkflow
from mobilerun_agents.agent.workflows.resources import RunSession, run_resources
from mobilerun_agents.config.user_config import MobileConfig, ToolsConfig
from tests.unit.device_fixtures import FakeDriver, fake_device


class PlanningProbe(Workflow):
    @step
    async def start(self, ctx: Context[PlanningState], ev: StartEvent) -> StopEvent:
        return StopEvent()


class Replies(MockLLM):
    _requests = PrivateAttr(default_factory=list)
    _calls = PrivateAttr(
        default_factory=lambda: [
            ("set_plan", {"subgoals": [" "]}),
            ("set_plan", {"subgoals": [" Read battery "]}),
            ("complete", {"success": True, "message": "Battery at 100%"}),
        ]
    )

    async def achat(self, messages, tools, tool_required, **kwargs):
        assert tool_required
        self._requests.append((messages, tools))
        name, args = self._calls[len(self._requests) - 1]
        return ChatResponse(
            message=ChatMessage(
                role="assistant",
                blocks=[ToolCallBlock(tool_name=name, tool_kwargs=args, tool_call_id="reply")],
            )
        )

    async def astream_chat(self, messages, **kwargs):
        async def chunks():
            yield await self.achat(messages, **kwargs)

        return chunks()


class NoSubgoalSelector(ActionSelector):
    async def select(self, ctx, device, memory, registry):
        pytest.fail("A complete planner turn must not run a child")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def memory():
    memory = RunMemory.for_planner(MobileConfig(), PlanningState(), "android")
    yield memory
    await memory.aclose()


@pytest.mark.anyio
async def test_llama_index_requires_a_valid_planner_tool_call(memory):
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(PlanningState(goal="Check the battery"))
    llm = Replies()
    planner = LlamaIndexPlanner(llm)

    plan = await planner.plan(ctx, LlamaIndexPromptMemory(memory))
    assert plan == Plan(("Read battery",))
    assert plan.findings == ()
    assert await planner.plan(ctx, LlamaIndexPromptMemory(memory)) == Finish(
        True, "Battery at 100%"
    )
    messages, tools = llm._requests[1]
    assert [tool.metadata.get_name() for tool in tools] == ["set_plan", "complete"]
    assert [message.role.value for message in messages] == ["system", "user", "user"]
    assert "Goal: Check the battery" in messages[1].content
    assert "previous response was invalid" in messages[-1].content


@pytest.mark.anyio
async def test_set_plan_carries_findings(memory):
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(PlanningState(goal="Compare battery levels"))
    llm = Replies()
    llm._calls = [("set_plan", {"subgoals": ["Check tablet"], "findings": ["Phone battery: 100%"]})]

    plan = await LlamaIndexPlanner(llm).plan(ctx, LlamaIndexPromptMemory(memory))

    assert plan == Plan(("Check tablet",), findings=("Phone battery: 100%",))
    _, (set_plan, _) = llm._requests[0]
    schema = set_plan.metadata.get_parameters_dict()
    assert schema["properties"]["findings"]["type"] == "array"
    assert schema["properties"]["findings"]["items"] == {"type": "string"}
    assert "findings" not in schema["required"]


@pytest.mark.anyio
@pytest.mark.parametrize("remaining", [0, 1])
async def test_last_planner_turn_offers_only_complete_even_during_repair(remaining, memory):
    ctx = Context[PlanningState](PlanningProbe())
    llm = Replies()
    llm._calls = [
        ("set_plan", {"subgoals": ["Read battery"]}),
        ("set_plan", {"subgoals": ["Retry battery"]}),
        ("complete", {"success": False, "message": "Battery settings are locked."}),
    ]
    planner = LlamaIndexPlanner(llm)

    await ctx.store.set_state(
        PlanningState(goal="Read battery", planner_turns=1, executor_steps=2, max_steps=5)
    )
    assert await planner.plan(ctx, LlamaIndexPromptMemory(memory)) == Plan(("Read battery",))
    await ctx.store.set_state(
        PlanningState(
            goal="Read battery", planner_turns=3 - remaining, executor_steps=2, max_steps=5
        )
    )
    assert await planner.plan(ctx, LlamaIndexPromptMemory(memory)) == Finish(
        False, "Battery settings are locked."
    )

    earlier, *last = llm._requests
    assert [tool.metadata.get_name() for tool in earlier[1]] == ["set_plan", "complete"]
    normal_prompt = earlier[0][0].content
    repeated_failure = "Repeated failures on the same kind of step"
    observed_or_unknown = (
        'Separate what you observed from what you infer. If the cause is unclear, say "unknown".'
    )
    assert "final planner turn" not in normal_prompt
    assert repeated_failure in normal_prompt
    assert "regardless of executor type" in normal_prompt
    assert "Do not just reword the subgoal" in normal_prompt
    assert (
        "try an approach the executor can do or call `complete` with success=false" in normal_prompt
    )
    assert (
        "say which capability was missing, based on the executor setup and results" in normal_prompt
    )
    assert observed_or_unknown in normal_prompt
    assert len(last) == 2
    for messages, tools in last:
        assert [tool.metadata.get_name() for tool in tools] == ["complete"]
        assert "final planner turn" in messages[-1].content
        assert "success=false" in messages[-1].content
        assert "state what blocked it" in messages[-1].content
        assert observed_or_unknown in messages[0].content
        assert repeated_failure not in messages[0].content
        assert "`set_plan`" not in messages[0].content


@pytest.mark.anyio
async def test_last_planner_turn_repairs_blank_failure_message(memory):
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(PlanningState(goal="Read battery", planner_turns=1, max_steps=1))
    llm = Replies()
    llm._calls = [
        ("complete", {"success": False, "message": " \t\n"}),
        ("complete", {"success": False, "message": "Battery settings are locked."}),
    ]

    assert await LlamaIndexPlanner(llm).plan(ctx, LlamaIndexPromptMemory(memory)) == Finish(
        False, "Battery settings are locked."
    )
    assert len(llm._requests) == 2
    messages, tools = llm._requests[-1]
    assert "previous response was invalid" in messages[-1].content
    assert [tool.metadata.get_name() for tool in tools] == ["complete"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "vision, protection", [(False, None), (True, None), (True, "secure"), (True, "tainted")]
)
async def test_planning_turn_uses_only_unprotected_live_images(
    monkeypatch, vision, protection, memory
):
    monkeypatch.setattr(
        "mobilerun_agents.agent.planner.llama_index.adapter_capabilities",
        lambda llm: Capabilities(vision=vision),
    )
    llm = Replies()
    llm._calls = [("complete", {"success": True, "message": "Battery at 100%"})]
    planner = LlamaIndexPlanner(llm)
    driver = FakeDriver()
    redactor = Redactor()
    if protection == "secure":
        driver.ui_tree["a11y_tree"][0]["isPassword"] = True
    elif protection == "tainted":
        redactor.mark_sensitive()
    async with fake_device(driver=driver) as device:
        screen = StepScreen(ScreenProvider(device, redactor=redactor))
        registry = ToolRegistry.from_tools(
            device, [], ToolsConfig(), screen=screen, redactor=redactor
        )
        session = RunSession(device, screen, registry, None, redactor)
        flow = PlanningWorkflow(
            planner, NoSubgoalSelector(), resource_manager=await run_resources(session, memory)
        )
        handler = flow.run(goal="Check the battery")
        assert (await handler).status.success

        state = await handler.ctx.store.get_state()
        assert state.current is not None
        live = screen.current(state.current)
        assert live is not None
        assert any(name == "screenshot" for name, _, _ in driver.calls) is vision
        ((messages, _),) = llm._requests
        assert state.current.ui.formatted_text in messages[-1].content
        assert all(
            not isinstance(block, ImageBlock) for msg in messages[:-1] for block in msg.blocks
        )
        images = [block for block in messages[-1].blocks if isinstance(block, ImageBlock)]
        if vision and protection is None:
            (image,) = images
            assert image.path is None and live.screenshot is not None
            with image.resolve_image() as stream:
                assert stream.read() == live.screenshot

            serializer = JsonSerializer()
            payload = json.dumps(handler.ctx.to_dict(serializer=serializer))
            restored = Context.from_dict(flow, json.loads(payload), serializer=serializer)
            restored_state = await restored.store.get_state()
            assert base64.b64encode(live.screenshot).decode() not in payload
            assert "screenshot" not in state.current.model_dump()
            assert restored_state.current.ui.model_dump() == state.current.ui.model_dump()
            assert screen.current(restored_state.current) is None
        else:
            assert not images


@pytest.mark.anyio
async def test_text_planner_does_not_read_pixels_from_a_bound_screen(monkeypatch, memory):
    # The default mock model is text-only, but a caller can bind a shared screen with pixels.
    async with fake_device() as device:
        screen = StepScreen(ScreenProvider(device))
        snapshot = await screen.observe(screenshot=True)
    live = screen.current(snapshot)
    assert live is not None and live.screenshot is not None

    def fail_on_read(_):
        pytest.fail("A text-only planner must not read bound pixels")

    monkeypatch.setattr(type(live), "screenshot", property(fail_on_read), raising=False)
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(PlanningState(goal="Check the battery", current=snapshot))
    llm = Replies()
    llm._calls = [("complete", {"success": True, "message": "Battery at 100%"})]
    assert await LlamaIndexPlanner(llm).with_screen(live).plan(
        ctx, LlamaIndexPromptMemory(memory)
    ) == Finish(True, "Battery at 100%")


@pytest.mark.anyio
async def test_planner_config_orders_blocks_and_keeps_findings_in_goal():
    state = PlanningState(goal="Check the battery", notes=["Measured 60% earlier"], executor="llm")
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(state)
    llm = Replies()
    llm._calls = [("complete", {"success": True, "message": "Done"})]
    config = MobileConfig(memory={"planner": {"blocks": ["goal", "setup"]}})
    memory = RunMemory.for_planner(config, state, "android")
    try:
        await LlamaIndexPlanner(llm).plan(ctx, LlamaIndexPromptMemory(memory))
    finally:
        await memory.aclose()
    (system, memory_message, step), _ = llm._requests[0]
    assert [message.role.value for message in (system, memory_message, step)] == [
        "system",
        "user",
        "user",
    ]
    assert memory_message.content.index("Goal: Check the battery") < memory_message.content.index(
        "Executor: an LLM"
    )
    assert "Measured 60% earlier" in memory_message.content


@pytest.mark.anyio
@pytest.mark.parametrize("insert_method", list(InsertMethod))
async def test_planner_request_renders_default_memory_order(insert_method):
    state = PlanningState(
        goal="Compare battery levels",
        executor="llm",
        notes=["Phone battery: 100%"],
        results=[
            SubgoalResult(
                subgoal="Open settings",
                status=TerminalStatus(success=True, message="Done", reason="complete"),
            ),
            SubgoalResult(
                subgoal="Read battery",
                status=TerminalStatus(success=True, message="100%", reason="complete"),
            ),
        ],
        current=StepSnapshot(
            ui=ScreenView(
                formatted_text="Battery 100%",
                phone_state={"packageName": "settings", "activityName": "Battery"},
                geometry=ModelGeometry(input_size=(100, 100)),
            )
        ),
    )
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(state)
    llm = Replies()
    llm._calls = [("set_plan", {"subgoals": ["Read tablet"]})]
    memory = RunMemory.for_planner(
        MobileConfig(memory={"insert_method": insert_method}), state, "android"
    )
    try:
        await LlamaIndexPlanner(llm).plan(ctx, LlamaIndexPromptMemory(memory))
    finally:
        await memory.aclose()

    messages, _ = llm._requests[0]
    expected_roles = (
        ["system", "user"] if insert_method is InsertMethod.SYSTEM else ["system", "user", "user"]
    )
    assert [message.role for message in messages] == expected_roles
    assert re.findall(r"^<(\w+)>$", messages[-2].content, re.M) == [
        "memory",
        "setup",
        "goal",
        "last_subgoal",
        "subgoal_history",
    ]
    assert sum(message.content.count("Phone battery: 100%") for message in messages) == 1
    assert "Battery 100%" in messages[-1].content


@pytest.mark.anyio
async def test_planner_blocks_render_latest_result_and_bounded_history():
    def result(subgoal, message="Done", **screen):
        return SubgoalResult(
            subgoal=subgoal,
            status=TerminalStatus(success=True, message=message, reason="complete"),
            **screen,
        )

    state = PlanningState(
        notes=["Battery is charged"],
        results=[
            result("Too old"),
            result("Oldest in range", "first line\nsecond line"),
            result("Recent"),
            result(
                "Latest",
                before_screen=("shop", "List"),
                after_screen=("shop", "Item"),
                screen_changed=True,
            ),
        ],
    )
    assert await NotesBlock().render(state) == 'Notes: ["Battery is charged"]'
    assert (await LastSubgoalBlock().render(state)).splitlines() == [
        "Latest executor subgoal result: Succeeded: Latest: Done",
        "Screen: shop/List → shop/Item (changed)",
        "Reason: complete",
    ]
    history = SubgoalHistoryBlock(history=2)
    content = await history.render(state)
    recent = "Subgoal results (older):\n- Succeeded: Recent: Done"
    assert content.splitlines() == [
        "Subgoal results (older):",
        "- Succeeded: Oldest in range: first line second line",
        "- Succeeded: Recent: Done",
    ]
    assert await history.atruncate(content, 1) == recent
    assert await history.atruncate(content, len(get_tokenizer()(content))) == ""


@pytest.mark.anyio
async def test_planner_first_turn_renders_pinned_memory_under_token_pressure():
    state = PlanningState(goal="Check battery")
    memory = RunMemory.for_planner(MobileConfig(memory={"token_limit": 1}), state, "android")
    try:
        (message,) = await memory.aget(state=state)
        assert "Goal: Check battery" in message.content
        assert "<subgoal_history>" not in message.content
        assert await memory.memory_blocks[-1].atruncate([], 1) == ""
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_planner_sends_device_context_only_in_step():
    state = PlanningState(
        goal="Check battery",
        results=[
            SubgoalResult(
                subgoal="Open settings",
                status=TerminalStatus(success=True, message="Done", reason="complete"),
                before_screen=("settings", "Main"),
                after_screen=("settings", "Battery"),
            )
        ],
        current=StepSnapshot(
            ui=ScreenView(
                formatted_text="Battery screen", geometry=ModelGeometry(input_size=(100, 100))
            ),
            device_context=[ContextItem(source="battery", kind="status", data={"level": 63})],
        ),
    )
    ctx = Context[PlanningState](PlanningProbe())
    await ctx.store.set_state(state)
    llm = Replies()
    llm._calls = [("set_plan", {"subgoals": ["Read battery"]})]
    memory = RunMemory.for_planner(MobileConfig(), state, "android")
    try:
        await LlamaIndexPlanner(llm).bind(None, None).plan(ctx, LlamaIndexPromptMemory(memory))
    finally:
        await memory.aclose()
    (system, memory_message, step), _ = llm._requests[0]
    assert "settings/Main → settings/Battery" in memory_message.content
    assert "<device_context>" in step.content and '"level": 63' in step.content
    assert "<device_context>" not in system.content + memory_message.content
