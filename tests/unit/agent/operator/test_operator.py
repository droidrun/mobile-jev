import asyncio
import json
import logging
from datetime import date
from enum import Enum
from pathlib import Path

import pytest
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.extensions import Extension, compile_tools, function
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from mobilerun.macro import load_macro
from mobilerun.macro.settings import get_macro_settings
from mobilerun.models.context import ContextItem
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    SerializationInfo,
    field_serializer,
)
from workflows import Context, Workflow, step
from workflows.events import StartEvent, StopEvent

from mobilerun_agents import (
    AgentOperator,
    PlanningOperator,
    Selection,
    tool,
)
from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.events import Acted, Finished
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.models.selection import SelectedCall
from mobilerun_agents.agent.operators import agent as agent_entry
from mobilerun_agents.agent.operators import consumers
from mobilerun_agents.agent.operators import planning as planning_entry
from mobilerun_agents.agent.planner import Finish, Plan, Planner
from mobilerun_agents.agent.workflows.core.state import Outcome, TerminalStatus
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, fake_device


class Answer(BaseModel):
    count: int


class Script(ActionSelector):
    def __init__(self, *calls):
        self.calls = iter(calls)

    async def select(self, ctx, device, memory, registry):
        name, args = next(self.calls)
        return Selection(calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs=args)])


class ScriptPlanner(Planner):
    def __init__(self):
        self.turn = 0

    async def plan(self, ctx, memory):
        self.turn += 1
        if self.turn == 1:
            return Plan(("enter text",))
        return Finish(success=True, message="done", output={"count": 1})


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_python_operators_honor_config_mask_settings(monkeypatch, planning):
    from mobilerun_agents.agent.operators import agent
    from mobilerun_agents.agent.operators import planning as planning_module

    config = MobileConfig()
    config.agent.mask_screens = True
    config.recording.mask_recordings = True
    captured = []

    async def execute(*args, **kwargs):
        captured.append(kwargs)
        return ExecutionResult(success=True, device="fake")

    module = planning_module if planning else agent
    monkeypatch.setattr(module, "execute_workflow", execute)
    with ConfigLoader.override(config):
        instance = (
            PlanningOperator(ScriptPlanner(), Script()) if planning else AgentOperator(Script())
        )
        await instance.do(fake_device(), "goal")
    assert captured[0]["mask_screens"] is True
    assert captured[0]["mask_recordings"] is True


@pytest.mark.parametrize("planning", [False, True])
def test_with_masking_returns_independent_handoff_copy(planning):
    vault = DictCredentials({"login": "example"})
    instance = PlanningOperator() if planning else AgentOperator()
    masked = instance.with_masking(
        screen_extensions=[vault], mask_screens=True, mask_recordings=True
    )
    assert masked is not instance
    assert masked._screen_extensions == (vault,)
    assert masked._mask_screens and masked._mask_recordings
    assert (
        not instance._screen_extensions
        and not instance._mask_screens
        and not instance._mask_recordings
    )


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_configured_notes_are_callable_and_visible_next_turn(planning, enabled):
    from mobilerun_agents.agent.planner import LlamaIndexPlanner
    from tests.unit.agent.planner.test_llama_index import Replies

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            assert ("note" in registry.by_name) is enabled
            messages = await memory.read(ctx)
            if enabled and not (await ctx.store.get_state()).notes:
                return Selection(
                    calls=[
                        SelectedCall(
                            tool_id="save", tool_name="note", tool_kwargs={"text": "Executor fact"}
                        )
                    ]
                )
            if enabled:
                assert any("Executor fact" in message.content for message in messages)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="done",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done"},
                    )
                ]
            )

    config = MobileConfig(recording={"enabled": False})
    if enabled:
        config.memory.executor.blocks.append("notes")
        config.memory.planner.blocks.append("notes")
    llm = Replies()
    llm._calls = ([("note", {"text": "Planner fact"})] if enabled else []) + [
        ("set_plan", {"subgoals": ["Look"], "findings": ["Screen fact"]}),
        ("complete", {"success": True, "message": "done"}),
    ]
    operator = (
        PlanningOperator(LlamaIndexPlanner(llm), Selector())
        if planning
        else AgentOperator(Selector())
    )
    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Save observations", max_steps=5)
    assert result.success
    if planning:
        assert result.steps == (5 if enabled else 3)
        assert ("note" in [tool.metadata.get_name() for tool in llm._requests[0][1]]) is enabled
        assert any("Screen fact" in msg.content for msg in llm._requests[-1][0])
        if enabled:
            assert any("Planner fact" in msg.content for msg in llm._requests[1][0])
            assert any("Planner fact" in msg.content for msg in llm._requests[-1][0])
            assert any("Executor fact" in msg.content for msg in llm._requests[-1][0])
            assert [tool.metadata.get_name() for tool in llm._requests[-1][1]] == ["complete"]
    else:
        assert result.steps == (2 if enabled else 1)


@pytest.mark.anyio
async def test_planner_can_save_note_without_budget_for_another_subgoal():
    from mobilerun_agents.agent.planner import LlamaIndexPlanner
    from tests.unit.agent.planner.test_llama_index import Replies

    config = MobileConfig(
        recording={"enabled": False},
        memory={"planner": {"blocks": ["notes"]}},
    )
    llm = Replies()
    llm._calls = [
        ("note", {"text": "Battery full"}),
        ("complete", {"success": True, "message": "done"}),
    ]
    with ConfigLoader.override(config):
        result = await PlanningOperator(LlamaIndexPlanner(llm), Script()).do(
            fake_device(), "Check the battery", max_steps=2
        )
    assert result.success and result.steps == 2
    (first, first_tools), (second, second_tools) = llm._requests
    assert [tool.metadata.get_name() for tool in first_tools] == ["note", "complete"]
    assert [tool.metadata.get_name() for tool in second_tools] == ["complete"]
    assert all("Battery full" not in message.content for message in first)
    assert any("Battery full" in message.content for message in second)
    assert "Note saved." in second[-1].content


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED", raising=False)
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    cfg = MobileConfig()
    cfg.tracing.enabled = False
    return cfg


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_operator_supplies_extensions_and_context_per_run(config, monkeypatch, planning):
    context_reads = []
    sessions = []

    class Service(Extension):
        async def context(self):
            context_reads.append(self)
            return [ContextItem(source="fixture", kind="status", data={"state": "ready"})]

    @tool
    async def count() -> int:
        """Return a fixture count."""
        return 1

    async def execute_workflow(
        factory, cfg, device, goal, tools, output, max_steps, timeout, **options
    ):
        assert device is phone and cfg is config
        assert tools == (count,) and output is Answer
        assert options["extensions"] is operator.extensions
        assert options["extensions"] == (service,)
        assert (goal, max_steps, timeout) == ("read it", 4, 2.5)
        assert options["recorder"] is recorder and options["full_evidence"] is False
        assert options.get("planning", False) is planning
        assert not context_reads or len(context_reads) == len(sessions)
        (item,) = await options["context_supplier"]()
        assert item.data == {"state": "ready"}
        sessions.append(item)
        return result

    monkeypatch.setattr(
        planning_entry if planning else agent_entry, "execute_workflow", execute_workflow
    )
    service = Service(name="fixture")
    result = ExecutionResult[Answer](success=True, output=Answer(count=1), device="demo")
    async with fake_device() as phone:
        recorder = ActionRecording(phone)
        options = dict(tools=[count], extensions=[service], recorder=recorder)
        operator = (
            PlanningOperator(ScriptPlanner(), Script(), **options)
            if planning
            else AgentOperator(Script(), **options)
        )
        assert not context_reads
        with ConfigLoader.override(config):
            for _ in range(2):
                returned = await operator.do(
                    phone, "read it", output=Answer, max_steps=4, timeout=2.5
                )
                assert returned is result
    assert context_reads == [service, service]


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_stock_operator_keeps_extension_tool_order_and_exclusions(config, planning):
    compiled = []
    dispatched = []

    def expand(bound):
        compiled.append(bound.__self__)

        async def read_status() -> str:
            return await bound()

        return (read_status,)

    class Service(Extension):
        @function
        async def ping(self) -> None:
            pass

        @function(to_atomic=expand)
        async def status(self) -> str:
            dispatched.append(self)
            return "ready"

        @function
        async def excluded(self) -> None:
            pass

    class Selector(Script):
        async def select(self, ctx, device, memory, registry):
            assert [name for name in registry.by_name if name.startswith("fixture__")] == [
                "fixture__ping",
                "fixture__read_status",
            ]
            return await super().select(ctx, device, memory, registry)

    config.tools.exclude = ["fixture.excluded"]
    service = Service(name="fixture")
    selector = Selector(
        ("fixture__read_status", {}),
        ("complete", {"success": True, "message": "done"}),
    )
    operator = (
        PlanningOperator(ScriptPlanner(), selector, extensions=(service,), record=False)
        if planning
        else AgentOperator(selector, extensions=(service,), record=False)
    )
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            result = await operator.do(phone, "Read the status", max_steps=5)
    assert result.success
    assert compiled == dispatched == [service]


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_execute_maps_result_and_exports_recorded_actions(config, planning):
    selector = Script(
        ("type", {"text": "sample text"}),
        (
            "complete",
            {"success": True, "message": "done", **({} if planning else {"output": {"count": 1}})},
        ),
    )
    operator = PlanningOperator(ScriptPlanner(), selector) if planning else AgentOperator(selector)
    driver = FakeDriver()
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            result = await operator.do(phone, "type some sample text", output=Answer)
    assert result.success and result.answer == "done"
    assert result.steps == (4 if planning else 2) and result.output == Answer(count=1)
    assert [call[0] for call in driver.calls if call[0] == "input_text"] == ["input_text"]
    folder = Path(result.trajectory_path)
    manifest = json.loads((folder / "run.json").read_text())
    assert manifest["status"] == "succeeded" and manifest["kind"] == "agent"
    assert {path.name for path in folder.iterdir()} == {"agent.json", "run.json", "steps.jsonl"}
    steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    assert [(step["i"], step["action"], step["by"]) for step in steps] == [(1, "type", "agent")]
    evidence = json.loads((folder / "agent.json").read_text())
    assert [(row["text"], row["step_ids"]) for row in evidence if row["kind"] == "plan"] == (
        [("enter text", [1])] if planning else []
    )
    assert [(row["text"], row["step_ids"]) for row in evidence if row["kind"] == "tool"] == [
        ("type", [1]),
        ("complete", []),
    ]
    macro_path = Path(get_macro_settings().macro_directory) / folder.name / "v1.jsonl"
    assert [
        (step.i, step.action.name, step.action.arguments["text"]) for step in load_macro(macro_path)
    ] == [(1, "type", "sample text")]


@pytest.mark.anyio
async def test_thought_links_to_entire_batch_but_tool_entries_keep_exact_links(config):
    class Batch(Script):
        async def select(self, ctx, device, memory, registry):
            if not (await ctx.store.get_state()).actions:
                return Selection(
                    calls=[
                        SelectedCall(tool_id=str(i), tool_name="type", tool_kwargs={"text": value})
                        for i, value in enumerate(("first", "second"))
                    ],
                    thought="Enter both values",
                )
            return await super().select(ctx, device, memory, registry)

    phone = fake_device()
    with ConfigLoader.override(config):
        result = await AgentOperator(Batch(("complete", {"success": True, "message": "done"}))).do(
            phone, "Type two values"
        )

    assert result.success
    evidence = json.loads((Path(result.trajectory_path) / "agent.json").read_text())
    assert [(entry["text"], entry["step_ids"]) for entry in evidence] == [
        ("Enter both values", [1, 2]),
        ("type", [1]),
        ("type", [2]),
        ("complete", []),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["parent-veto", "disabled", "config-disabled", "reused"])
async def test_caller_recorder_ownership_and_opt_out(config, tmp_path, kind):
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    recorder = ScreenRecording(phone, runs_dir=tmp_path / "runs")
    selector = Script(
        ("type", {"text": "fixture"}),
        ("complete", {"success": True, "message": "done"}),
    )
    if kind == "config-disabled":
        config.recording.enabled = False
    async with phone, recorder:
        with ConfigLoader.override(config), recording_scope(enabled=kind != "parent-veto"):
            result = await AgentOperator(
                selector, record=False if kind == "disabled" else None, recorder=recorder
            ).do(phone, "type")
        assert result.success
        assert not (tmp_path / "macros").exists()
        assert [verb for verb, _, _ in driver.calls].count("input_text") == 1
        if kind == "reused":
            assert result.trajectory_path == str(recorder.run_dir)
            manifest = json.loads((recorder.run_dir / "run.json").read_text())
            step = json.loads((recorder.run_dir / "steps.jsonl").read_text())
            assert manifest["status"] == "running" and step["by"] == "agent"
            assert set(step["screens"]) == {"before", "after"}
            await phone.type("caller still recording")
            assert recorder.step_index == 2
        else:
            assert result.trajectory_path is None and recorder.step_index == 0
            assert not recorder.run_dir.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("exit_kind", ["unsuccessful", "error", "cancel"])
async def test_owned_recording_finalizes_without_macro_on_unsuccessful_exit(
    config, tmp_path, exit_kind
):
    acted = asyncio.Event()

    class Selector(Script):
        async def select(self, ctx, device, memory, registry):
            if any(call[0] == "input_text" for call in driver.calls):
                acted.set()
                if exit_kind == "error":
                    raise RuntimeError("fixture failure")
                if exit_kind == "cancel":
                    await asyncio.Future()
            return await super().select(ctx, device, memory, registry)

    driver = FakeDriver()
    phone = fake_device(driver=driver)
    selector = Selector(
        ("type", {"text": "fixture"}),
        ("complete", {"success": False, "message": "not done"}),
    )
    with ConfigLoader.override(config):
        task = asyncio.create_task(AgentOperator(selector).do(phone, "type"))
        await asyncio.wait_for(acted.wait(), 5)
        if exit_kind == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif exit_kind == "error":
            with pytest.raises(RuntimeError, match="fixture failure"):
                await task
        else:
            assert not (await task).success
    (folder,) = (tmp_path / "runs").iterdir()
    manifest = json.loads((folder / "run.json").read_text())
    assert manifest["status"] == ("cancelled" if exit_kind == "cancel" else "failed")
    assert json.loads((folder / "steps.jsonl").read_text())["ok"] is True
    assert not (tmp_path / "macros").exists()


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_operator_memory_blocks_are_available_to_each_agent(config, monkeypatch, planning):
    from mobilerun_agents import StateBlock
    from mobilerun_agents.agent.memory import registry as block_registry
    from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState

    monkeypatch.setattr(block_registry.plugins, "discover", lambda group: {})

    class LocalBlock(StateBlock[AgentState | PlanningState, str]):
        name: str = "local"
        priority: int = 3
        role: str

        async def render(self, state):
            return f"{self.role}: {state.goal}"

    class Selector(Script):
        async def select(self, ctx, device, memory, registry):
            (message,) = await memory.read(ctx)
            goal = next(goals)
            assert f"executor: {goal}" in message.content
            child_memories.append(memory._source)
            return await super().select(ctx, device, memory, registry)

    class LocalPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            (message,) = await memory.read(ctx)
            assert "planner: read count" in message.content
            self.turn += 1
            if self.turn <= 2:
                return Plan((f"enter text {self.turn}",))
            return Finish(success=True, message="done")

    config.memory.executor.blocks = config.memory.planner.blocks = ["local"]
    goals = iter(["enter text 1", "enter text 2"] if planning else ["read count"])
    child_memories = []
    contexts = []

    def factory(context):
        contexts.append(context)
        return LocalBlock(role=context.agent)

    calls = [("complete", {"success": True, "message": "done"})] * (2 if planning else 1)
    selector = Selector(*calls)
    factories = {"local": factory}
    operator = (
        PlanningOperator(LocalPlanner(), selector, memory_blocks=factories)
        if planning
        else AgentOperator(selector, memory_blocks=factories)
    )
    with ConfigLoader.override(config):
        assert (await operator.do(fake_device(), "read count")).success
    if planning:
        first, second = child_memories
        assert first.memory_blocks[0] is not second.memory_blocks[0]
        assert [context.agent for context in contexts] == ["executor", "planner", "executor"]
        assert contexts[1].state.executor == "custom"
    else:
        assert [context.agent for context in contexts] == ["executor"]


@pytest.mark.anyio
async def test_planning_rejects_invalid_child_memory_before_device_observation(config):
    provider = ScriptedStateProvider(AssertionError("must not observe with invalid memory"))

    config.memory.executor.blocks = ["local"]
    # Returning a wrong name can only be detected by actually building the block.
    from mobilerun_agents.agent.memory.blocks.goal import GoalBlock

    operator = PlanningOperator(
        ScriptPlanner(), Script(), memory_blocks={"local": lambda _: GoalBlock()}
    )
    with ConfigLoader.override(config), pytest.raises(ValueError, match=r"'local'.*'goal'"):
        await operator.do(fake_device(state_provider=provider), "read count")
    assert provider.calls == []


@pytest.mark.anyio
async def test_typed_planning_uses_untyped_decision_executor_completion(config):
    from mobilerun_agents.agent.action_selector import DecisionSelector
    from mobilerun_agents.agent.action_selector.decision_model.base import Decision

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            schema = request.registry["complete"]
            assert "output" not in schema["properties"]
            index = next(
                i
                for i, option in enumerate(request.options)
                if option.action.name == "complete" and option.action.arguments["success"]
            )
            return Decision(option_index=index)

    class TypedPlanner(ScriptPlanner):
        def bind(self, output_schema, repair):
            assert output_schema == Answer.model_json_schema()
            return self

    class TypedAgent(Script):
        async def select(self, ctx, device, memory, registry):
            schema = registry.by_name["complete"].metadata.get_parameters_dict()
            assert "output" in schema["properties"]
            return await super().select(ctx, device, memory, registry)

    config.recording.enabled = False
    planner = PlanningOperator(TypedPlanner(), DecisionSelector(Model(), vision="off"))
    agent = AgentOperator(
        TypedAgent(("complete", {"success": True, "message": "done", "output": {"count": 2}}))
    )
    with ConfigLoader.override(config):
        result = await planner.do(fake_device(), "read count", output=Answer)
        agent_result = await agent.do(fake_device(), "read count", output=Answer)
    assert result.success and result.steps == 3 and result.output == Answer(count=1)
    assert agent_result.success and agent_result.output == Answer(count=2)


@pytest.mark.anyio
async def test_run_telemetry_uses_actual_run_configuration(config, monkeypatch):
    from mobilerun import telemetry

    events = []
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: None)
    config.tracing.enabled = False
    config.agent.system_prompt = "custom private prompt"
    selector = Script(("complete", {"success": True, "message": "done"}))
    with ConfigLoader.override(config):
        result = await AgentOperator(selector).do(
            fake_device(), "private goal", max_steps=7, timeout=60
        )
    assert result.success
    started = next(props for name, props in events if name == "run_started")
    assert set(started) == {
        "run_id",
        "goal",
        "llms",
        "tools",
        "max_steps",
        "timeout",
        "vision",
        "reasoning",
        "enable_tracing",
        "custom_prompts",
    }
    assert started["max_steps"] == 7
    assert started["timeout"] == 60
    assert started["llms"] == {
        "manager": "None",
        "executor": "None",
        "fast_agent": "None",
        "app_opener": "None",
    }
    assert started["vision"] == {"manager": False, "executor": False, "fast_agent": False}
    assert started["reasoning"] is False
    assert started["enable_tracing"] is False
    assert started["custom_prompts"] == {"system_prompt": "custom"}
    assert "complete" in started["tools"].split(",")
    assert started["goal"] == "private goal"
    assert "custom private prompt" not in str(events)
    finished = next(props for name, props in events if name == "run_finished")
    assert set(finished) == {
        "run_id",
        "success",
        "steps",
        "unique_packages_count",
        "unique_activities_count",
    }


@pytest.mark.anyio
async def test_sensitive_tool_payload_is_in_action_evidence(config, caplog, monkeypatch):
    marker = "fixture-sensitive-text"
    captured = []
    acted = []
    original_event = consumers.ConsoleLog.event

    def capture_event(console, event):
        if isinstance(event, Acted):
            acted.append(event)
        return original_event(console, event)

    monkeypatch.setattr(consumers.ConsoleLog, "event", capture_event)

    @tool
    async def record_sensitive(text: str, phone: AsyncDevice) -> str:
        """Receive a sensitive fixture value."""
        captured.append(text)
        await phone.type(text)
        return f"received {text}"

    class SensitiveScript(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            if selection.calls[0].tool_name == "record_sensitive":
                selection.thought = f"Use {marker}"
            return selection

    selector = SensitiveScript(
        ("record_sensitive", {"text": marker}),
        ("complete", {"success": True, "message": "done"}),
    )
    phone = fake_device()
    with ConfigLoader.override(config):
        result = await AgentOperator(selector, [record_sensitive]).do(phone, "record it")
    assert result.success and marker not in result.answer
    assert captured == [marker]
    assert marker not in caplog.text
    action = next(event for event in acted if event.action.action.name == "record_sensitive")
    assert action.action.action.arguments == {"text": marker}
    assert action.step_ids == [1]
    folder = Path(result.trajectory_path)
    evidence = (folder / "agent.json").read_text()
    assert marker in evidence
    assert [entry["step_ids"] for entry in json.loads(evidence) if entry["kind"] == "tool"] == [
        [1],
        [],
    ]
    steps = folder / "steps.jsonl"
    assert marker in steps.read_text()


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["mailbox", "sms"])
@pytest.mark.parametrize("alias", [False, True])
async def test_message_reads_use_ordinary_agent_evidence(config, caplog, kind, alias):
    from llama_index.core.llms import ChatMessage, ChatResponse
    from mobilerun_sdk.types.numbers.message_list_response import Item

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    code = "314159"
    secret = code if kind == "mailbox" else f"Year 2026. Your fixture SMS code is {code}."

    class Mail(Extension):
        default_name = "email"
        address = None

        @function
        async def wait_for_code(self) -> str:
            """Read the fixture verification code."""
            return secret

    class Number(Extension):
        default_name = "sms"
        id = "fake"
        phone_number = device_id = None

        async def wait_for_code(self):
            raise AssertionError("only messages should be read")

        async def send(self, to, text):
            raise AssertionError("no SMS should be sent")

        @function
        async def messages(self) -> list[Item]:
            """Read the fixture SMS."""
            return [
                Item(
                    id="fixture-message",
                    kind="message",
                    body=secret,
                    createdAt="2026-01-01T00:00:00Z",
                    occurredAt="2026-01-01T00:00:00Z",
                    direction="inbound",
                    status="received",
                )
            ]

    class Model(LLMSelector):
        requests = []

        async def _achat(self, messages, **kwargs):
            self.requests.append(messages)
            match len(self.requests):
                case 1:
                    text = f'<invoke name="{tool_name}"></invoke>'
                case 2:
                    text = f'<invoke name="type"><parameter name="text">{code}</parameter></invoke>'
                case _:
                    text = (
                        '<invoke name="complete"><parameter name="success">true</parameter>'
                        f'<parameter name="message">Code: {code}</parameter></invoke>'
                    )
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content=f"<function_calls>{text}</function_calls>"
                )
            )

    phone = fake_device()
    extension, tool_name = (
        (Mail(), "email__wait_for_code") if kind == "mailbox" else (Number(), "sms__messages")
    )
    if alias:
        extension = type(extension)(name="verification_inbox")
        tool_name = f"{extension.name}__{tool_name.split('__', 1)[1]}"
    caplog.set_level("DEBUG", logger="mobilerun_agents.agent.logs.console")
    model = Model(vision="off")
    with ConfigLoader.override(config):
        result = await AgentOperator(model, extensions=[extension]).do(phone, "Read a message")
    assert result.success and len(model.requests) == 3
    assert code in result.answer
    assert any(code in (message.content or "") for message in model.requests[1])
    folder = Path(result.trajectory_path)
    evidence = (folder / "agent.json").read_text()
    assert code in evidence
    assert code in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["mailbox", "sms"])
async def test_framework_code_is_available_as_tool_feedback(config, caplog, monkeypatch, kind):
    from types import SimpleNamespace

    from llama_index.core.llms import ChatMessage, ChatResponse
    from mobilerun.core.mailbox import CloudMailbox
    from mobilerun.core.phone_number import CloudPhoneNumber

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    code = "314159"

    async def otp(*args, **kwargs):
        return SimpleNamespace(data=SimpleNamespace(code=code))

    async def messages(*args, **kwargs):
        return [
            SimpleNamespace(
                id="fixture",
                direction="inbound",
                status="received",
                occurred_at=None,
                body=f"Your code is {code}",
                peer_number=None,
                detected_sender=None,
            )
        ]

    if kind == "mailbox":
        extension = CloudMailbox("fixture")
        monkeypatch.setattr(extension._mailboxes, "otp", otp)
        read = "email__wait_for_code"
    else:
        extension = CloudPhoneNumber("fixture")
        monkeypatch.setattr(extension._numbers, "messages", messages)
        read = "sms__wait_for_code"

    class Model(LLMSelector):
        requests = []

        async def _achat(self, messages, **kwargs):
            prompt = "\n".join(message.model_dump_json() for message in messages)
            self.requests.append(prompt)
            match len(self.requests):
                case 1:
                    call = f'<invoke name="{read}"></invoke>'
                case 2:
                    if code in prompt:
                        call = f'<invoke name="type"><parameter name="text">{code}</parameter></invoke>'
                    else:
                        call = '<invoke name="wait"></invoke>'
                case _:
                    call = (
                        '<invoke name="complete"><parameter name="success">true</parameter>'
                        '<parameter name="message">Done</parameter></invoke>'
                    )
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content=f"<function_calls>{call}</function_calls>"
                )
            )

    class CodeDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            assert text == code
            return await super().input_text(text, **kwargs)

    driver = CodeDriver()
    model = Model(vision="off")
    caplog.set_level("DEBUG", logger="mobilerun_agents.agent.logs.console")
    with ConfigLoader.override(config):
        result = await AgentOperator(model, extensions=[extension]).do(
            fake_device(driver=driver), "Type the code from the message"
        )
    first, next_step, later = model.requests
    assert code in next_step
    assert code not in first and code in later
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1
    assert result.success
    folder = Path(result.trajectory_path)
    evidence = (folder / "agent.json").read_text()
    assert code in evidence
    assert code in caplog.text
    steps = folder / "steps.jsonl"
    assert code in steps.read_text()


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_screens_remain_live_without_saving_pngs(config, planning):
    driver = FakeDriver()
    finish = ("complete", {"success": True, "message": "done"})
    seen = []

    @tool
    async def protect(value: str) -> None:
        """Accept a private fixture value."""

    class VisionScript(Script):
        async def select(self, ctx, device, memory, registry):
            snapshot = (await ctx.store.get_state()).current
            _, live = await registry.screen.with_image(snapshot)
            seen.append(live.screenshot if live is not None else None)
            return await super().select(ctx, device, memory, registry)

    async with fake_device(driver=driver) as phone:
        with ConfigLoader.override(config):
            first = VisionScript(("protect", {"value": "fixture-sensitive-vision"}), finish)
            sensitive = await AgentOperator(first, tools=[protect]).do(phone, "first run")
            selector = VisionScript(finish)
            later_operator = (
                PlanningOperator(ScriptPlanner(), selector) if planning else AgentOperator(selector)
            )
            later = await later_operator.do(phone, "later run")
    async with fake_device() as fresh:
        with ConfigLoader.override(config):
            clean = await AgentOperator(VisionScript(finish)).do(fresh, "fresh device")
    assert sensitive.success and later.success and clean.success
    assert len(seen) == 4 and all(
        image and image.startswith(b"\x89PNG\r\n\x1a\n") for image in seen
    )
    for run in (sensitive, later, clean):
        assert not list(Path(run.trajectory_path).rglob("*.png"))


@pytest.mark.anyio
async def test_cancelled_batch_keeps_evidence_for_completed_call(config):
    entered = asyncio.Event()

    @tool
    async def write_first(phone: AsyncDevice) -> None:
        """Write the first value."""
        await phone.type("first")

    @tool
    async def stall() -> None:
        """Pause before committing a second action."""
        entered.set()
        await asyncio.Future()

    class Batch(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            return Selection(
                calls=[
                    SelectedCall(tool_id=name, tool_name=name, tool_kwargs={})
                    for name in ("write_first", "stall")
                ]
            )

    config.agent.parallel_tools = True
    phone = fake_device()
    recorder = ActionRecording(phone)
    async with phone, recorder:
        with ConfigLoader.override(config):
            task = asyncio.create_task(
                AgentOperator(Batch(), [write_first, stall], recorder=recorder).do(phone, "test")
            )
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert recorder.step_index == 1
    entries = json.loads((recorder.run_dir / "agent.json").read_text())
    assert [entry for entry in entries if entry["kind"] == "tool"] == [
        {"kind": "tool", "text": "write_first", "step_ids": [1]}
    ]


@pytest.mark.anyio
async def test_overlapping_agents_link_only_their_own_tool_rows(config):
    phone = fake_device()
    recorder = ActionRecording(phone)
    started = asyncio.Event()
    release = asyncio.Event()
    second_selected = asyncio.Event()

    @tool
    async def first(phone: AsyncDevice) -> None:
        """Write two values with an intervening pause."""
        await phone.type("first-start")
        started.set()
        await release.wait()
        await phone.type("first-end")

    @tool
    async def second(phone: AsyncDevice) -> None:
        """Write a single value."""
        await phone.type("second")

    class Second(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            second_selected.set()
            return selection

    finish = ("complete", {"success": True, "message": "done"})
    async with phone, recorder:
        with ConfigLoader.override(config):
            a = asyncio.create_task(
                AgentOperator(Script(("first", {}), finish), [first], recorder=recorder).do(
                    phone, "first"
                )
            )
            await asyncio.wait_for(started.wait(), 5)
            b = asyncio.create_task(
                AgentOperator(Second(("second", {}), finish), [second], recorder=recorder).do(
                    phone, "second"
                )
            )
            try:
                await asyncio.wait_for(second_selected.wait(), 5)
                right = await asyncio.wait_for(b, 5)
            finally:
                release.set()
                left = await a
    assert left.success and right.success
    entries = json.loads((recorder.run_dir / "agent.json").read_text())
    assert {
        entry["text"]: entry["step_ids"]
        for entry in entries
        if entry["kind"] == "tool" and entry["text"] != "complete"
    } == {"first": [1, 3], "second": [2]}


@pytest.mark.anyio
@pytest.mark.parametrize("child_task", [False, True])
async def test_agent_links_only_rows_committed_in_the_tool_task(config, child_task):
    phone = fake_device()
    recorder = ActionRecording(phone)
    started = asyncio.Event()
    release = asyncio.Event()

    @tool
    async def write_twice(phone: AsyncDevice) -> None:
        """Write around a concurrent host action."""
        await phone.type("first")
        started.set()
        await release.wait()
        if child_task:
            await asyncio.create_task(phone.type("last"))
        else:
            await phone.type("last")

    selector = Script(("write_twice", {}), ("complete", {"success": True, "message": "done"}))
    async with phone, recorder:
        with ConfigLoader.override(config):
            task = asyncio.create_task(
                AgentOperator(selector, [write_twice], recorder=recorder).do(phone, "test")
            )
            try:
                await asyncio.wait_for(started.wait(), 5)
                await phone.type("host")
            finally:
                release.set()
                result = await task
    assert result.success
    rows = [
        json.loads(line) for line in (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    ]
    assert [row["args"]["text"] for row in rows] == ["first", "host", "last"]
    entries = json.loads((recorder.run_dir / "agent.json").read_text())
    [entry] = [
        entry for entry in entries if entry["kind"] == "tool" and entry["text"] == "write_twice"
    ]
    assert entry["step_ids"] == [1, 3]


@pytest.mark.anyio
@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
async def test_operator_links_memory_in_agent_json_at_any_log_level(config, caplog, level):
    class MemorySelector(Script):
        async def select(self, ctx, device, memory, registry):
            if not (await ctx.store.get_state()).actions:
                await memory.read(ctx, selector="jev")
            return await super().select(ctx, device, memory, registry)

    caplog.set_level(level, logger="mobilerun_agents.agent.logs.console")
    selector = MemorySelector(
        ("type", {"text": "fixture"}), ("complete", {"success": True, "message": "done"})
    )
    with ConfigLoader.override(config):
        result = await AgentOperator(selector).do(fake_device(), "goal")
    folder = Path(result.trajectory_path)
    entries = json.loads((folder / "agent.json").read_text())
    [memory] = [entry for entry in entries if entry["kind"] == "memory"]
    assert memory["step_ids"] == [1] and "Goal: goal" in memory["text"]
    assert ("memory:" in caplog.text) is (level == logging.DEBUG)
    assert not (folder / "memory").exists()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "success, expected",
    [(True, "Goal achieved."), (False, "Goal cannot be achieved with the available actions.")],
)
async def test_absent_completion_message_only_gets_a_display_default(
    config, caplog, success, expected
):
    selector = Script(("complete", {"success": success, "message": None}))
    caplog.set_level("INFO", logger="mobilerun_agents.agent.logs.console")
    with ConfigLoader.override(config):
        result = await AgentOperator(selector).do(fake_device(), "do the task")
    assert result.answer == expected and result.success is success
    assert any(expected in message for message in caplog.messages)
    source = (Path(result.trajectory_path) / "agent.json").read_text()
    assert expected not in source


@pytest.mark.anyio
async def test_subgoal_display_default_does_not_replace_raw_message(config, caplog):
    replanning = asyncio.Event()
    may_finish = asyncio.Event()
    reported = asyncio.Event()

    class PausedPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            if (await ctx.store.get_state()).results:
                replanning.set()
                await may_finish.wait()
            return await super().plan(ctx, memory)

    class ProgressLog(logging.Handler):
        def emit(self, record):
            if record.getMessage() == "✓ subgoal: Goal achieved.":
                reported.set()

    planner = PausedPlanner()
    selector = Script(("complete", {"success": True, "message": None}))
    caplog.set_level("INFO", logger="mobilerun_agents.agent.logs.console")
    logger = logging.getLogger("mobilerun_agents.agent.logs.console")
    progress_log = ProgressLog()
    logger.addHandler(progress_log)
    try:
        with ConfigLoader.override(config):
            task = asyncio.create_task(
                PlanningOperator(planner, selector).do(fake_device(), "do the task")
            )
            try:
                await asyncio.wait_for(replanning.wait(), timeout=5)
                await asyncio.wait_for(reported.wait(), timeout=5)
            finally:
                may_finish.set()
                result = await task
    finally:
        logger.removeHandler(progress_log)
    assert result.answer == "done"
    assert "✓ subgoal: Goal achieved." in caplog.messages
    source = (Path(result.trajectory_path) / "agent.json").read_text()
    assert "Goal achieved." not in source


@pytest.mark.anyio
async def test_owned_recording_records_each_extension_invocation_once(config):
    class Service(Extension):
        default_name = "service"

        @function
        async def ping(self, value: str) -> str:
            """Return the provided value."""
            return value

    service = Service()
    selector = Script(
        ("service__ping", {"value": "one"}),
        ("service__ping", {"value": "two"}),
        ("complete", {"success": True, "message": "done"}),
    )
    with ConfigLoader.override(config):
        result = await AgentOperator(selector, extensions=[service]).do(fake_device(), "ping")
    rows = [
        json.loads(row)
        for row in (Path(result.trajectory_path) / "steps.jsonl").read_text().splitlines()
    ]
    assert [row["args"] for row in rows] == [
        {"name": "service.ping", "arguments": {"value": "one"}},
        {"name": "service.ping", "arguments": {"value": "two"}},
    ]
    assert service.recorder is None


@pytest.mark.anyio
async def test_batch_records_ordinary_input_and_vault_reference(config):
    marker = "fixture-private-batch-value"
    driver = FakeDriver()
    seen = []

    class Batch(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            state = await ctx.store.get_state()
            if not state.actions:
                return Selection(
                    calls=[
                        SelectedCall(
                            tool_id="ordinary", tool_name="type", tool_kwargs={"text": marker}
                        ),
                        SelectedCall(
                            tool_id="vault", tool_name="vault__type_secret_sample", tool_kwargs={}
                        ),
                    ]
                )
            seen.extend(state.actions)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="finish",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done"},
                    )
                ]
            )

    config.agent.parallel_tools = True
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"sample": marker}, device=phone)
        with ConfigLoader.override(config):
            result = await AgentOperator(Batch(), extensions=[vault]).do(phone, "enter the value")
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 2
    steps = (Path(result.trajectory_path) / "steps.jsonl").read_text()
    typed, row = map(json.loads, steps.splitlines())
    assert typed["args"]["text"] == marker
    assert row["args"] == {"name": "vault.type_secret", "arguments": {"name": "sample"}}
    assert seen[0].action.arguments == {"text": marker}


@pytest.mark.anyio
async def test_nested_vault_tool_masks_later_screen_content(config):
    marker = "fixture-visible-vault-value"

    class EchoDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **kwargs)

    class VerifyScreen(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            if selection.calls[0].tool_name == "complete":
                snapshot = (await ctx.store.get_state()).current
                snapshot, live = await registry.screen.with_image(snapshot)
                assert marker not in snapshot.ui.model_dump_json()
                assert "***" in snapshot.ui.formatted_text
                assert live is not None and live.screenshot is not None
            return selection

    driver = EchoDriver()
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"sample": marker}, device=phone)
        credential = next(
            member
            for member in compile_tools([vault])
            if member.name.endswith(".type_secret_sample")
        )

        class Fill(Extension):
            default_name = "fill"

            @function
            async def saved(self) -> None:
                """Type a saved value using the vault tool."""
                await credential.invoke({})

        selector = VerifyScreen(
            ("fill__saved", {}), ("complete", {"success": True, "message": "done"})
        )
        with ConfigLoader.override(config):
            result = await AgentOperator(
                selector, extensions=[vault, Fill()], mask_screens=True
            ).do(phone, "fill it")
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1


@pytest.mark.anyio
async def test_vault_action_exports_reference_without_fetching_value_into_state(config):
    marker = "vault-fixture-credential"
    driver = FakeDriver()
    selector = Script(
        ("vault__type_secret_sample", {}),
        ("complete", {"success": True, "message": "Entered saved password"}),
    )
    async with fake_device(driver=driver) as phone:
        credentials = DictCredentials({"app": {"sample": {"password": marker}}}, device=phone)
        with ConfigLoader.override(config):
            result = await AgentOperator(selector, extensions=[credentials]).do(
                phone, "enter the saved password"
            )
    assert result.success
    assert [verb for verb, _, _ in driver.calls].count("input_text") == 1
    folder = Path(result.trajectory_path)
    steps = (folder / "steps.jsonl").read_text()
    [row] = map(json.loads, steps.splitlines())
    assert row["ok"] and row["error"] is None
    assert row["args"] == {"name": "vault.type_secret", "arguments": {"name": "sample"}}
    assert marker not in steps
    assert marker not in (folder / "agent.json").read_text()
    macro_path = Path(get_macro_settings().macro_directory) / folder.name / "v1.jsonl"
    macro = load_macro(macro_path)
    assert marker not in macro_path.read_text()
    assert [(step.action.name, step.action.arguments["name"]) for step in macro] == [
        ("extension_call", "vault.type_secret")
    ]


@pytest.mark.anyio
async def test_abnormal_planning_finish_reports_shared_step_count(config, monkeypatch):
    finished = []

    class FailingSelector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            raise RuntimeError("fixture executor failure")

    original_finish = consumers.ConsoleLog.finish

    def capture(console, success, message, steps, folder):
        finished.append(steps)
        return original_finish(console, success, message, steps, folder)

    monkeypatch.setattr(consumers.ConsoleLog, "finish", capture)
    with (
        ConfigLoader.override(config),
        pytest.raises(RuntimeError, match="fixture executor failure"),
    ):
        await PlanningOperator(ScriptPlanner(), FailingSelector()).do(fake_device(), "goal")
    assert finished == [1]


@pytest.mark.anyio
async def test_cancellation_during_second_planner_turn_reports_three_steps(config, caplog):
    second_turn = asyncio.Event()

    class BlockingPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            if self.turn == 1:
                second_turn.set()
                await asyncio.Future()
            return await super().plan(ctx, memory)

    caplog.set_level(logging.INFO, logger="mobilerun_agents.agent.logs.console")
    config.recording.enabled = False
    selector = Script(("complete", {"success": True, "message": "done"}))
    with ConfigLoader.override(config):
        run = asyncio.create_task(
            PlanningOperator(BlockingPlanner(), selector).do(fake_device(), "goal")
        )
        try:
            await asyncio.wait_for(second_turn.wait(), 5)
        finally:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run

    assert "cancelled (3 steps)" in caplog.text


class Aliased(BaseModel):
    order_id: str = Field(alias="orderId")


class SplitAliases(BaseModel):
    order_id: str = Field(validation_alias="incomingId", serialization_alias="outgoingId")


class Status(str, Enum):
    READY = "ready"


class StrictOutput(BaseModel):
    model_config = ConfigDict(strict=True)
    day: date
    status: Status


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"orderId": "A1"}, Aliased(orderId="A1")),
        ({"incomingId": "A1"}, SplitAliases(incomingId="A1")),
        (
            {"day": "2026-01-02", "status": "ready"},
            StrictOutput(day=date(2026, 1, 2), status=Status.READY),
        ),
        (None, RootModel[None](None)),
    ],
)
async def test_typed_output_preserves_validated_json(config, planning, raw, expected):
    class Planner(ScriptPlanner):
        async def plan(self, ctx, memory):
            return Finish(success=True, message="done", output=raw)

    selector = Script(("complete", {"success": True, "message": "done", "output": raw}))
    operator = PlanningOperator(Planner(), selector) if planning else AgentOperator(selector)
    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "read order", output=type(expected))

    assert result.success and result.output == expected


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [None, {"count": "fixture-value"}])
async def test_missing_or_invalid_public_output_fails_without_values(config, caplog, payload):
    class InvalidOutputWorkflow(Workflow):
        @step
        async def finish(self, ctx: Context, ev: StartEvent) -> StopEvent:
            outcome = Outcome(
                status=TerminalStatus(success=True, reason="complete"),
                output=payload,
            )
            ctx.write_event_to_stream(Finished(steps=1))
            return StopEvent(result=outcome)

    async with fake_device() as phone:
        result = await consumers.execute_workflow(
            InvalidOutputWorkflow,
            config,
            phone,
            "read",
            (),
            Answer,
            1,
            5,
            memory_factory=lambda: RunMemory.for_executor(config, "android"),
            record=False,
        )
    assert not result.success and result.output is None
    assert "fixture-value" not in result.answer
    assert [
        record.getMessage() for record in caplog.records if record.name == consumers.__name__
    ] == [result.answer]


@pytest.mark.anyio
async def test_public_output_does_not_require_contextual_serialization(config, caplog):
    marker = "fixture-contextual-output"

    class ContextualOutput(BaseModel):
        text: str = marker

        @field_serializer("text")
        def serialize_text(self, value: str, info: SerializationInfo) -> str:
            return info.context["prefix"] + value

    selector = Script(("complete", {"success": True, "message": "done", "output": {}}))
    with ConfigLoader.override(config):
        result = await AgentOperator(selector).do(fake_device(), "read", output=ContextualOutput)

    assert result.success and result.output == ContextualOutput(text=marker)
    assert not [r for r in caplog.records if r.name == consumers.__name__]


@pytest.mark.anyio
@pytest.mark.parametrize("exit_kind", ["success", "failure", "cancellation"])
@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("planning", [False, True])
async def test_run_memory_closes_after_workflow(
    config, monkeypatch, caplog, exit_kind, close_fails, planning
):
    started = asyncio.Event()
    operations = []
    used = []
    closed = []
    original_close = RunMemory.aclose

    async def close(memory):
        operations.append("close")
        closed.append(memory)
        await original_close(memory)
        if close_fails:
            raise RuntimeError("fixture close failure")

    async def stop(memory):
        used.append(memory._source)
        started.set()
        try:
            if exit_kind == "failure":
                raise ValueError("fixture workflow failure")
            if exit_kind == "cancellation":
                await asyncio.Future()
        finally:
            operations.append("workflow exited")

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            await stop(memory)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="complete",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done"},
                    )
                ]
            )

    class Planner(ScriptPlanner):
        async def plan(self, ctx, memory):
            await stop(memory)
            return Finish(True, "done")

    monkeypatch.setattr(RunMemory, "aclose", close)
    operator = PlanningOperator(Planner(), Selector()) if planning else AgentOperator(Selector())
    with ConfigLoader.override(config):
        run = asyncio.create_task(operator.do(fake_device(), "goal"))
        await asyncio.wait_for(started.wait(), 5)
        if exit_kind == "cancellation":
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        elif exit_kind == "failure":
            with pytest.raises(ValueError, match="fixture workflow failure"):
                await run
        else:
            assert (await run).success

    assert operations == ["workflow exited", "close"]
    assert len(used) == len(closed) == 1 and used[0] is closed[0]
    if planning:
        assert [block.name for block in used[0].memory_blocks] == config.memory.planner.blocks
    assert ("Unable to close run memory" in caplog.text) == close_fails
    assert "fixture close failure" not in caplog.text
