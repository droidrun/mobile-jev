import asyncio
import json
import logging
from contextlib import AsyncExitStack
from io import BytesIO
from pathlib import Path

import pytest
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, ImageBlock
from llama_index.core.memory import Memory
from llama_index.core.tools import ToolSelection
from mobilerun.core.extensions import Extension, function
from mobilerun.core.runs import ActionRecording, recording_scope
from mobilerun.core.screen import ScreenProvider
from mobilerun.utils.redaction import Redactor, secret_scope
from mobilerun_core import AsyncDevice, NoFocusedInput
from PIL import Image
from pydantic import BaseModel, field_validator

from tests.unit.device_fixtures import FakeDriver, fake_device


class Output(BaseModel):
    count: int


class Bench(Extension):
    default_name = "bench"

    @function
    async def ping(self, text: str) -> str:
        """Report the bench status."""
        return text


def call(name, **kwargs):
    return ToolSelection(tool_id=f"call-{name}", tool_name=name, tool_kwargs=kwargs)


def complete(**kwargs):
    return call("complete", success=True, message="done", **kwargs)


class Phone(FakeDriver):
    def __init__(self, screens, has_tree=False):
        super().__init__(
            supported=(
                {"tap", "input_text", "screenshot", "get_ui_tree"}
                if has_tree
                else {"tap", "input_text", "screenshot"}
            )
        )
        self.screens = iter(screens)
        self.captures = 0
        self.has_tree = has_tree

    async def input_text(self, text, **options):
        self.ui_tree["a11y_tree"][0]["text"] = text
        return await super().input_text(text, **options)

    async def screenshot(self, hide_overlay=True):
        self.captures += 1
        value = next(self.screens, b"")
        return value if value.startswith(b"\x89PNG") else self.screenshot_bytes


class Selector:
    def __init__(self, choices, on_select):
        self.choices = iter(choices)
        self.on_select = on_select
        self.history = []
        self.repairs = []

    async def select(self, ctx, device, memory, registry):
        from mobilerun_agents.agent.action_selector.base import Selection
        from mobilerun_agents.agent.memory import read_memory

        self.history.append(await read_memory(memory, ctx))
        state = await ctx.store.get_state()
        self.repairs.append(state.repair)
        self.on_select(state)
        choice = next(self.choices)
        if isinstance(choice, Exception):
            raise choice
        return Selection(calls=choice if isinstance(choice, list) else [choice])


async def run(
    tmp_path,
    monkeypatch,
    choices,
    screens,
    on_select=lambda state: None,
    on_write=lambda: None,
    max_steps=None,
    selector=None,
    has_tree=False,
    record=False,
    veto=False,
    extensions=(),
    **settings,
):
    from mobilerun_agents.agent.memory.memory import RunMemory
    from mobilerun_agents.agent.tools.declarations.decorator import tool
    from mobilerun_agents.agent.tools.registry import ToolRegistry
    from mobilerun_agents.agent.workflows.agent import AgentWorkflow
    from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
    from mobilerun_agents.agent.workflows.resources import RunSession, run_resources
    from mobilerun_agents.config.user_config import MobileConfig, ToolsConfig

    driver = Phone(screens, has_tree)
    device = fake_device(driver=driver)
    extensions = (Bench(name="bench"), *extensions)
    if selector is None:
        selector = Selector(choices, on_select)
    if hasattr(selector, "captures_at_entry"):
        selector.driver = driver

    @tool
    async def write(text: str) -> str:
        """Write a public value."""
        on_write()
        return text

    @tool(sensitive_parameters=frozenset({"text"}))
    async def write_sensitive(text: str, phone: AsyncDevice) -> str:
        """Write a sensitive value."""
        await phone.type(text)
        return text

    @tool
    async def tap_twice(phone: AsyncDevice) -> None:
        """Tap two different points."""
        await phone.tap(3, 4)
        await asyncio.create_task(phone.tap(5, 6))

    memory = RunMemory.for_executor(MobileConfig(), driver.platform)
    try:
        async with AsyncExitStack() as stack:
            redactor = Redactor()
            rec = None
            if record:
                rec = await stack.enter_async_context(
                    ActionRecording(device, runs_dir=tmp_path / "runs", redactor=redactor)
                )
            stack.enter_context(recording_scope(enabled=not veto))
            stack.enter_context(secret_scope(redactor=redactor))
            screen = StepScreen(ScreenProvider(device, redactor=redactor))
            registry = ToolRegistry.from_tools(
                device,
                [write, write_sensitive, tap_twice],
                ToolsConfig(),
                settings.get("output"),
                extensions=extensions,
                screen=screen,
                recorder=rec,
                redactor=redactor,
            )
            session = RunSession(device, screen, registry, rec, redactor)
            workflow = AgentWorkflow(
                selector, resource_manager=await run_resources(session, memory), **settings
            )
            handler = workflow.run(goal="Test", max_steps=max_steps)
            events = [event async for event in handler.stream_events()]
            result = await handler
            return result, await handler.ctx.store.get_state(), events, driver, selector
    finally:
        await memory.aclose()


@pytest.mark.parametrize("delay", [None, 0], ids=["default", "disabled"])
def test_observe_settles_after_action_without_charging_a_step(tmp_path, monkeypatch, delay):
    from mobilerun_agents.agent.events import Finished, Observed
    from mobilerun_agents.config.user_config import AgentConfig

    packages = iter(["loading.app", "loaded.app"])
    calls = []

    async def refresh(self, **options):
        calls.append("refresh")
        self.ui_tree["phone_state"]["packageName"] = next(packages)
        return await FakeDriver.get_ui_tree(self, **options)

    async def wait(self, seconds):
        calls.append(("wait", seconds))

    monkeypatch.setattr(Phone, "get_ui_tree", refresh)
    monkeypatch.setattr(AsyncDevice, "wait", wait)
    config = AgentConfig() if delay is None else AgentConfig(settle_delay=delay)
    result, state, events, phone, _ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [call("write", text="open"), complete()],
            [b"A", b"B"],
            has_tree=True,
            config=config,
        )
    )
    assert result.status.success
    expected = ["refresh", ("wait", 0.1), "refresh"] if delay is None else ["refresh", "refresh"]
    assert calls == expected
    assert [(event.step, event.package) for event in events if isinstance(event, Observed)] == [
        (1, "loading.app"),
        (2, "loaded.app"),
    ]
    assert [event.steps for event in events if isinstance(event, Finished)] == [2]
    assert state.current.ui.phone_state["packageName"] == "loaded.app"
    assert phone.captures == 0


@pytest.mark.parametrize("delegated", [False, True])
def test_jev_abstention_stops_without_repair_or_fallback(tmp_path, monkeypatch, delegated):
    from mobilerun_agents.agent.action_selector import DecisionSelector, DelegatingSelector
    from mobilerun_agents.agent.events import Repaired
    from tests.unit.agent.action_selector.test_delegating_selector import Model, Stub

    decision = Model(*[("wait", 0.2)] * 4)
    primary = DecisionSelector(decision, "off", min_confidence=0.7)
    delegate = Stub()
    selector = DelegatingSelector(primary, delegate) if delegated else primary

    async def check():
        result, state, events, _, _ = await run(
            tmp_path, monkeypatch, [], [b"A"], selector=selector
        )
        assert not result.status.success and result.status.reason == "abstained"
        assert not state.actions and state.repairs == 0
        assert not any(isinstance(event, Repaired) for event in events)
        assert len(decision.requests) == 1 and not delegate.calls
        assert state.repair is None

    asyncio.run(check())


@pytest.mark.parametrize(
    ("explicit", "confidence", "target_confidence", "message"),
    [
        (
            False,
            0.32,
            0.61,
            "Unfinished: the decision model's best choice (wait, confidence 0.32) "
            "was below the cutoff 0.7, so no action was taken.",
        ),
        (
            False,
            0.85,
            0.2,
            "Unfinished: the decision model's best choice (wait, target confidence 0.2) "
            "was below the cutoff 0.7, so no action was taken.",
        ),
        (
            True,
            0.32,
            None,
            "Unfinished: the decision model handed the subgoal back without acting "
            "(it chose 'unfinished').",
        ),
    ],
    ids=["below-cutoff", "target-below-cutoff", "explicit"],
)
def test_jev_abstention_outcome_keeps_raw_decision_and_choices(
    tmp_path, monkeypatch, explicit, confidence, target_confidence, message
):
    from mobilerun_agents.agent.action_selector import DecisionSelector
    from mobilerun_agents.agent.action_selector.decision_model.base import Decision
    from tests.unit.agent.action_selector.test_typesafe_decision_model import Model

    def answer(request):
        index = next(i for i, option in enumerate(request.options) if option.action.name == "wait")
        return Decision(
            option_index=None if explicit else index,
            confidence=confidence,
            target_confidence=target_confidence,
            thought="  The search field is visible.\n",
        )

    result, _, _, _, _ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [],
            [b"A"],
            selector=DecisionSelector(Model(answer), "off", min_confidence=0.7),
        )
    )
    assert result.status.reason == "abstained" and result.status.message == message
    details = result.status.jev_abstention
    assert details is not None
    assert details.choice == ("abstain" if explicit else "wait")
    assert details.confidence == confidence and details.cutoff == 0.7
    assert details.target_confidence == target_confidence
    assert details.thought == "  The search field is visible.\n"
    assert "wait 1" in details.choices and "complete 2" in details.choices
    assert "input_text" not in details.choices


def test_abstention_does_not_store_model_images(tmp_path, monkeypatch):
    from mobilerun_agents.agent.action_selector.base import Selection

    class AbstainAfterActions(Selector):
        async def select(self, ctx, device, memory, registry):
            state = await ctx.store.get_state()
            if len(state.actions) < 2:
                return await super().select(ctx, device, memory, registry)
            return Selection(abstained=True)

    selector = AbstainAfterActions(
        [call("write", text="first"), call("write", text="next")],
        lambda _: None,
    )
    result, state, *_ = asyncio.run(
        run(tmp_path, monkeypatch, [], [b"A", b"B", b"C"], selector=selector)
    )

    assert result.status.reason == "abstained"
    assert result.status.message == "Unfinished: the selector took no action."
    assert not any(path.is_file() for path in tmp_path.rglob("*"))
    assert '"screenshot":' not in state.model_dump_json()


@pytest.mark.parametrize("record,veto", [(False, False), (True, True)])
def test_happy_path_renders_last_step_without_persisting_model_image(
    tmp_path, monkeypatch, record, veto
):
    from mobilerun_agents.agent.events import Acted, Finished, Observed, Selected

    result, state, events, phone, selector = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [call("tap", x=1, y=2), complete()],
            [b"A", b"B"],
            record=record,
            veto=veto,
            has_tree=True,
        )
    )
    assert result.status.success and result.status.message == "done"
    assert [
        type(event) for event in events if type(event) in {Observed, Selected, Acted, Finished}
    ] == [Observed, Selected, Acted, Observed, Selected, Acted, Finished]
    action = state.actions[0]
    assert action.action.arguments == {"x": 1, "y": 2}
    assert action.screen_changed is False
    assert phone.captures == 0
    (message,) = selector.history[-1]
    assert message.role == "user"
    assert 'tap({"x": 1, "y": 2}) · ok=true' in message.content
    assert all(not isinstance(block, ImageBlock) for block in message.blocks)
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_action_retains_projection_not_selected_screenshot(tmp_path, monkeypatch):
    selected = []
    _, state, *_ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [complete()],
            [b"A"],
            on_select=lambda s: selected.append(s.current),
        )
    )
    assert state.actions[0].before == selected[0]
    assert "screenshot" not in state.actions[0].before.model_dump()


def test_abstention_metadata_masks_a_known_value(tmp_path, monkeypatch):
    from mobilerun_agents.agent.action_selector.base import Selection
    from mobilerun_agents.agent.workflows.core.state import JevAbstention

    marker = "fixture-sensitive-abstention"

    class AbstainAfterTyping(Selector):
        async def select(self, ctx, device, memory, registry):
            if not (await ctx.store.get_state()).actions:
                return await super().select(ctx, device, memory, registry)
            return Selection(
                abstained=True,
                jev_abstention=JevAbstention(
                    choice="abstain",
                    confidence=None,
                    target_confidence=None,
                    cutoff=0.8,
                    thought=f"Echo: {marker}",
                    choices=f"Choice: {marker}",
                ),
            )

    selector = AbstainAfterTyping([call("write_sensitive", text=marker)], lambda _: None)
    result, state, *_ = asyncio.run(
        run(tmp_path, monkeypatch, [], [], selector=selector, has_tree=True)
    )
    assert result.status.reason == "abstained"
    assert marker not in result.model_dump_json()
    assert marker not in state.model_dump_json()


def test_record_and_memory_use_the_base_action_name(tmp_path, monkeypatch):
    selected = call("bench__ping", text="ready")
    result, state, _, _, selector = asyncio.run(
        run(tmp_path, monkeypatch, [selected, complete()], [b"A", b"B"])
    )
    assert result.status.success
    record = state.actions[0]
    assert record.ok
    assert record.action.name == "bench.ping"
    assert record.action.arguments == {"text": "ready"}
    assert record.action.scope == "extension"

    assert record.call_id == selected.tool_id
    (message,) = selector.history[-1]
    assert 'bench.ping({"text": "ready"}) · ok=true:' in message.content


def test_workflows_do_not_render_prompts():
    from mobilerun_agents.agent import workflows

    root = Path(workflows.__file__).parent
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if "render_prompt" in path.read_text()
    ]
    assert offenders == []


def test_repair_keeps_same_observation_and_records_only_valid_calls(tmp_path, monkeypatch):
    from mobilerun_agents.agent.events import Repaired

    result, state, events, phone, selector = asyncio.run(
        run(tmp_path, monkeypatch, [call("unknown"), call("write", text=12), complete()], [b"A"])
    )
    assert result.status.success
    assert [record.action.name for record in state.actions] == ["complete"]
    assert phone.captures == 1
    assert sum(1 for event in events if isinstance(event, Repaired)) == 2
    assert [event.reason for event in events if isinstance(event, Repaired)] == selector.repairs[1:]
    assert selector.repairs[0] is None and state.repair is None
    assert all("Invalid arguments" not in message.content for message in selector.history[-1])


def test_repair_budget_ends_without_saving_an_image(tmp_path, monkeypatch):
    result, state, _, phone, selector = asyncio.run(
        run(tmp_path, monkeypatch, [call("unknown")] * 4, [b"A"])
    )
    assert not result.status.success and result.status.reason == "repair_attempts"
    assert not state.actions and not list(tmp_path.rglob("*.png"))
    assert phone.captures == 1 and len(selector.history) == 4


@pytest.mark.parametrize("exhausted", [False, True])
def test_rejected_sensitive_selection_reuses_projection_during_repair(
    tmp_path, monkeypatch, exhausted
):
    from mobilerun_agents.config.user_config import AgentConfig

    marker = "FAKE_REPAIR_VALUE"
    cfg = AgentConfig()
    cfg.decision.max_response_repair_attempts = 1
    rejected = call("write_sensitive", text=marker, unexpected=1)
    choices = [call("write", text=marker if exhausted else "ordinary"), rejected]
    choices.append(rejected if exhausted else complete())
    present = []
    result, state, *_ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            choices,
            [b"A", b"B"],
            config=cfg,
            on_select=lambda s: present.append(s.current.at),
        )
    )
    assert result.status.reason == ("repair_attempts" if exhausted else "complete")
    assert len(present) == 3 and present[0] != present[1] == present[2]
    assert not list(tmp_path.rglob("*.png"))
    assert '"screenshot":' not in state.model_dump_json()


def test_selector_parse_error_becomes_a_repair(tmp_path, monkeypatch):
    from mobilerun_agents.agent.action_selector.llm.calls import InvalidResponse
    from mobilerun_agents.agent.events import Repaired

    result, _, events, phone, selector = asyncio.run(
        run(tmp_path, monkeypatch, [InvalidResponse("Malformed model reply"), complete()], [b"A"])
    )
    assert result.status.success and phone.captures == 1
    assert any(isinstance(event, Repaired) for event in events)
    assert selector.repairs == [None, "Malformed model reply"]


@pytest.mark.parametrize("record", [False, True])
def test_acted_links_each_tool_to_its_committed_primitives(tmp_path, monkeypatch, record):
    from mobilerun_agents.agent.events import Acted
    from mobilerun_agents.config.user_config import AgentConfig

    choices = [call("tap", x=1, y=2), call("tap_twice"), complete()]
    result, _, events, *_ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            choices,
            [],
            has_tree=True,
            record=record,
            config=AgentConfig(settle_delay=0),
        )
    )
    assert result.status.success
    assert [event.step_ids for event in events if isinstance(event, Acted)] == (
        [[1], [2, 3], []] if record else [[], [], []]
    )


@pytest.mark.parametrize("record", [False, True])
def test_sensitive_action_does_not_expose_its_value(tmp_path, monkeypatch, record):
    from mobilerun_agents.agent.events import Acted, Selected

    value = "fixture-sensitive-input"
    choices = [call("write_sensitive", text=value), complete()]
    result, state, events, phone, selector = asyncio.run(
        run(tmp_path, monkeypatch, choices, [b"before", b"live after"], record=record)
    )
    assert result.status.success and [name for name, *_ in phone.calls].count("input_text") == 1
    event = next(event for event in events if isinstance(event, Acted))
    assert event.step_ids == ([1] if record else [])
    assert event.action.action.arguments == {"text": "***"}
    assert value not in event.action.model_dump_json()
    assert all(
        value not in event.model_dump_json() for event in events if isinstance(event, Selected)
    )
    assert value not in state.model_dump_json()
    assert value not in "\n".join(message.model_dump_json() for message in selector.history[-1])
    if record:
        [steps] = (tmp_path / "runs").glob("*/steps.jsonl")
        assert json.loads(steps.read_text())["args"]["text"] == "***"
        assert value not in steps.read_text()
        assert {path.name for path in steps.parent.iterdir()} == {"run.json", "steps.jsonl"}
    assert phone.captures == 2
    assert not list(tmp_path.rglob("*.png"))
    assert '"screenshot":' not in state.model_dump_json()


def test_verification_code_is_not_in_acted_or_workflow_state(tmp_path, monkeypatch, caplog):
    from mobilerun.core.extensions import Extension

    from mobilerun_agents.agent.events import Acted

    code = "314159"

    class Mail(Extension):
        default_name = "email"
        address = None

        @function
        async def wait_for_code(self) -> str:
            """Read the test code."""
            return code

    choices = [
        call("email__wait_for_code"),
        call("type", text=code),
        call("complete", success=True, message=code),
    ]
    result, state, events, phone, _ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            choices,
            [b"initial", b"before typing", b"live after typing"],
            record=True,
            has_tree=True,
            extensions=(Mail(),),
        )
    )

    assert result.status.success and [name for name, *_ in phone.calls].count("input_text") == 1
    actions = [event for event in events if isinstance(event, Acted)]
    assert [event.step_ids for event in actions] == [[1], [2], []]
    assert all(code not in event.action.model_dump_json() for event in actions)
    assert code not in state.model_dump_json()
    assert code not in caplog.text


def test_output_schema_is_validated_before_completing(tmp_path, monkeypatch):
    from mobilerun_agents.agent.events import Finished

    result, state, events, *_ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [complete(output={"count": "1"}), complete(output={"count": 2})],
            [b"A", b"A"],
            output=Output,
        )
    )
    assert result.status.success and result.output == {"count": 2}
    assert state.outcome == result.status
    assert "output" not in state.outcome.model_dump()
    assert [record.ok for record in state.actions] == [False, True]
    (finished,) = (event for event in events if isinstance(event, Finished))
    assert "outcome" not in finished.model_dump()


def test_invalid_outputs_stop_at_the_validation_budget(tmp_path, monkeypatch):
    invalid = complete(output={"count": "FAKE_INVALID_OUTPUT_SECRET"})
    result, state, *_ = asyncio.run(
        run(tmp_path, monkeypatch, [invalid, invalid], [b"A", b"A"], output=Output)
    )
    assert not result.status.success and result.status.reason == "output_attempts"
    assert result.status.message == "count: Input should be a valid integer"
    assert [record.ok for record in state.actions] == [False, False]


def test_completion_without_a_message_records_empty_feedback(tmp_path, monkeypatch):
    result, state, *_ = asyncio.run(
        run(tmp_path, monkeypatch, [call("complete", success=True, message=None)], [b"A"])
    )
    assert result.status.success and result.status.message is None
    assert state.actions[0].summary == ""


def png(color):
    stream = BytesIO()
    Image.new("RGB", (10, 10), color).save(stream, "PNG")
    return stream.getvalue()


def chat_selector(vision):
    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    class Chat(LLMSelector):
        def __init__(self):
            super().__init__(vision)
            self.requests = []
            self.captures_at_entry = []
            self.replies = iter(
                [
                    '<invoke name="write"><parameter name="text">hello</parameter></invoke>',
                    '<invoke name="complete"><parameter name="success">true</parameter>'
                    '<parameter name="message">done</parameter></invoke>',
                ]
            )

        async def select(self, ctx, device, memory, registry):
            self.captures_at_entry.append(self.driver.captures)
            return await super().select(ctx, device, memory, registry)

        async def _achat(self, messages, **kwargs):
            self.requests.append(messages)
            reply = next(self.replies)
            if reply is None:
                return None
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"<function_calls>{reply}</function_calls>",
                )
            )

    return Chat()


def test_empty_llm_response_repairs_on_same_observation(tmp_path, monkeypatch):
    from mobilerun_agents.agent.events import Repaired

    selector = chat_selector("off")
    selector.replies = iter(
        [
            None,
            '<invoke name="complete"><parameter name="success">true</parameter>'
            '<parameter name="message">done</parameter></invoke>',
        ]
    )
    result, state, events, phone, _ = asyncio.run(
        run(tmp_path, monkeypatch, [], [b"A"], selector=selector)
    )
    reason = "No tool selected; choose an available tool."
    assert result.status.success and phone.captures == 1 and len(selector.requests) == 2
    assert [event.reason for event in events if isinstance(event, Repaired)] == [reason]
    assert state.repair is None
    assert [message.role for message in selector.requests[1]] == ["system", "user", "user"]
    assert reason not in selector.requests[1][-2].content
    assert f"<repair>{reason}</repair>" in selector.requests[1][-1].content


def test_workflow_commits_only_accepted_llm_turns(tmp_path, monkeypatch):
    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
    from mobilerun_agents.config.user_config import AgentConfig

    class Chat(LLMSelector):
        stored = []

        async def select(self, ctx, device, memory, registry):
            self.stored.append(await memory.aget_all())
            return await super().select(ctx, device, memory, registry)

        async def _achat(self, messages, **kwargs):
            reply = [
                '<invoke name="write"><parameter name="text">reject</parameter></invoke>' * 2,
                '<invoke name="write"><parameter name="text">repair</parameter></invoke>',
                '<invoke name="complete"><parameter name="success">true</parameter>'
                '<parameter name="message">done</parameter></invoke>',
            ][len(self.stored) - 1]
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"<function_calls>{reply}</function_calls>",
                )
            )

    selector = Chat("off", AgentConfig(parallel_tools=True))
    result, _, _, _, _ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [],
            [],
            selector=selector,
            config=AgentConfig(parallel_tools=False),
        )
    )
    assert result.status.success
    assert [len(messages) for messages in selector.stored] == [0, 0, 2]
    assert "Call exactly one tool" in selector.stored[2][0].content


def test_workflow_scrubs_a_newly_learned_code_before_replay(tmp_path, monkeypatch):
    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    code = "739265"

    class Chat(LLMSelector):
        async def select(self, ctx, device, memory, registry):
            self.memory = memory
            self.redactor = registry.redactor
            return await super().select(ctx, device, memory, registry)

        async def _achat(self, messages, **kwargs):
            if self.redactor.redact(code) == code:
                thought = f"Found {code}."
                reply = '<invoke name="write"><parameter name="text">learn</parameter></invoke>'
            else:
                stored = await self.memory.aget_all()
                assert len(stored) == 2
                assert all(code not in msg.model_dump_json() for msg in (*stored, *messages))
                assert "Found ***." in stored[1].content
                thought = "Done."
                reply = (
                    '<invoke name="complete"><parameter name="success">true</parameter>'
                    '<parameter name="message">done</parameter></invoke>'
                )
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"{thought} <function_calls>{reply}</function_calls>",
                )
            )

    selector = Chat("off")
    result, _, _, _, _ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [],
            [],
            selector=selector,
            on_write=lambda: selector.redactor.remember_codes(code),
        )
    )
    assert result.status.success


@pytest.mark.anyio
@pytest.mark.parametrize("oversize", [False, True])
async def test_ollama_default_window_caps_accepted_chat_history(tmp_path, monkeypatch, oversize):
    from mobilerun_agents.agent.action_selector.llm.factory import build_llm
    from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
    from mobilerun_agents.config.user_config import MemoryConfig

    llm = await build_llm("ollama", "offline-fixture")
    assert llm.context_window == 32_768

    class Chat(LlamaIndexLLMSelector):
        budgets = []
        history_sizes = []

        async def select(self, ctx, device, memory, registry):
            self.budgets.append(memory.token_limit * memory.chat_history_token_ratio)
            self.history_sizes.append(len(await memory.aget_all()))
            return await super().select(ctx, device, memory, registry)

        async def _achat(self, messages, **kwargs):
            reply = [
                "",
                '<invoke name="write"><parameter name="text">learn</parameter></invoke>',
                '<invoke name="complete"><parameter name="success">true</parameter>'
                '<parameter name="message">done</parameter></invoke>',
            ][len(self.budgets) - 1]
            thought = " note" * 18_000 if oversize and len(self.budgets) == 2 else ""
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"{thought}<function_calls>{reply}</function_calls>",
                )
            )

    selector = Chat(llm, vision="off")
    result, _, _, _, _ = await run(tmp_path, monkeypatch, [], [], selector=selector)
    assert result.status.success
    assert selector.budgets == [0.7 * 24_576] * 3
    assert selector.history_sizes == [0, 0, 0 if oversize else 2]
    assert MemoryConfig().token_limit == 50_000


@pytest.mark.anyio
@pytest.mark.parametrize("provider", ["openai_like", "openrouter", "grok", "gemini"])
@pytest.mark.parametrize("explicit_window", [False, True])
async def test_context_cap_distinguishes_explicit_window_from_fallback(
    tmp_path, monkeypatch, provider, explicit_window
):
    from mobilerun_agents.agent.action_selector.llm.factory import build_llm
    from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector

    # Even explicitly setting the same number as the library fallback is meaningful.
    options = {"context_window": 3900} if explicit_window else {}
    llm = await build_llm(provider, "offline-fixture", "fake", **options)

    class Chat(LlamaIndexLLMSelector):
        budgets = []

        async def select(self, ctx, device, memory, registry):
            self.budgets.append(memory.token_limit)
            return await super().select(ctx, device, memory, registry)

        async def _achat(self, messages, **kwargs):
            reply = (
                '<invoke name="write"><parameter name="text">first</parameter></invoke>'
                if len(self.budgets) == 1
                else '<invoke name="complete"><parameter name="success">true</parameter>'
                '<parameter name="message">done</parameter></invoke>'
            )
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"<function_calls>{reply}</function_calls>",
                )
            )

    selector = Chat(llm, vision="off", supports_native=False)
    result, _, _, _, _ = await run(tmp_path, monkeypatch, [], [], selector=selector)
    assert result.status.success
    expected = 2925 if explicit_window else 50_000
    assert selector.budgets[-1] == expected
    assert selector.budgets == [expected] * 2


@pytest.mark.parametrize("vision,captures", [("off", 0), ("on", 2), ("only", 2)])
def test_tree_screenshot_is_only_fetched_by_vision_selector(
    tmp_path, monkeypatch, vision, captures
):
    images = [png("red"), png("blue")]
    selector = chat_selector(vision)
    result, state, _, phone, _ = asyncio.run(
        run(tmp_path, monkeypatch, [], images, selector=selector, has_tree=True)
    )
    assert result.status.success
    assert phone.captures == captures
    assert selector.captures_at_entry == ([0, 1] if captures else [0, 0])
    for messages in selector.requests:
        assert any(isinstance(block, ImageBlock) for block in messages[-1].blocks) == bool(captures)
    assert '"screenshot":' not in state.model_dump_json()


@pytest.mark.parametrize(
    "resource_id,changed,line",
    [
        ("next", True, "Previous action changed the screen"),
        ("first", False, "Previous action did not change the screen"),
    ],
)
def test_structural_screen_change_is_live_model_context(
    tmp_path, monkeypatch, resource_id, changed, line
):
    ids = iter(["first", resource_id])

    async def refresh(self, **options):
        self.ui_tree["a11y_tree"][0]["resourceId"] = next(ids)
        return await FakeDriver.get_ui_tree(self, **options)

    monkeypatch.setattr(Phone, "get_ui_tree", refresh)
    selector = chat_selector("off")
    result, state, _, phone, _ = asyncio.run(
        run(tmp_path, monkeypatch, [], [], selector=selector, has_tree=True)
    )
    assert result.status.success and state.actions[0].screen_changed is changed
    assert phone.captures == 0 and selector.captures_at_entry == [0, 0]
    assert not selector.requests[0][-1].content.startswith("Previous action")
    assert selector.requests[1][-1].content.splitlines()[0] == line
    assert "<last_step>" in selector.requests[1][-3].content
    assert "Screen changed:" in selector.requests[1][-3].content
    assert selector.requests[1][-2].content == 'write({"text": "hello"})'


@pytest.mark.parametrize(
    "error,expected",
    [
        (RuntimeError("FAKE_UNKNOWN_SDK_SECRET"), "RuntimeError"),
        (NoFocusedInput("Focus an editable field"), "NoFocusedInput"),
    ],
)
def test_run_tool_feedback_only_exposes_value_safe_messages(tmp_path, monkeypatch, error, expected):
    def fail():
        raise error

    _, state, _, _, selector = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [call("write", text="hello"), complete()],
            [b"A", b"B"],
            on_write=fail,
        )
    )
    assert not state.actions[0].ok
    (message,) = selector.history[-1]
    assert f"ok=false: {expected}\n" in message.content


def test_untracked_tool_exception_text_is_not_in_public_artifacts(tmp_path, monkeypatch, caplog):
    from mobilerun_agents import AgentOperator, tool
    from mobilerun_agents.config.loader import ConfigLoader
    from mobilerun_agents.config.user_config import MobileConfig

    marker = "FAKE_UNKNOWN_SDK_SECRET"

    @tool
    async def lookup() -> str:
        """Simulate a failing SDK request."""
        raise RuntimeError(f"https://example.invalid/?api_key={marker}")

    cfg = MobileConfig()
    cfg.analytics.enabled = cfg.tracing.enabled = False
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_RUN_SCREEN_MODE", "none")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    caplog.set_level(logging.DEBUG, logger="mobilerun_agents.agent.logs.console")
    selector = Selector([call("lookup"), complete()], lambda state: None)
    with ConfigLoader.override(cfg):
        result = asyncio.run(AgentOperator(selector, [lookup]).do(fake_device(), "fake"))

    assert result.success
    [evidence] = (tmp_path / "runs").glob("*/agent.json")
    assert "RuntimeError" in caplog.text and "lookup" in evidence.read_text()
    assert marker not in caplog.text and marker not in evidence.read_text()


def test_rejected_output_is_not_echoed_in_public_answer(tmp_path, monkeypatch):
    from mobilerun_agents import AgentOperator
    from mobilerun_agents.config.loader import ConfigLoader
    from mobilerun_agents.config.user_config import MobileConfig

    cfg = MobileConfig()
    cfg.agent.max_output_validation_attempts = 1
    cfg.analytics.enabled = cfg.tracing.enabled = False
    selector = Selector(
        [complete(output={"count": "FAKE_INVALID_OUTPUT_SECRET"})], lambda state: None
    )
    with ConfigLoader.override(cfg):
        result = asyncio.run(
            AgentOperator(selector, record=False).do(fake_device(), "fake", output=Output)
        )

    assert not result.success and result.answer == "count: Input should be a valid integer"


def test_rejected_output_mapping_key_is_kept_in_live_memory_but_not_feedback():
    from mobilerun_agents import AgentOperator
    from mobilerun_agents.config.loader import ConfigLoader
    from mobilerun_agents.config.user_config import MobileConfig

    class Counts(BaseModel):
        counts: dict[str, int]

    class TypedOutput(BaseModel):
        results: list[Counts]

    marker = "FAKE_MAPPING_KEY_SECRET"
    cfg = MobileConfig()
    cfg.agent.max_output_validation_attempts = 2
    cfg.analytics.enabled = cfg.tracing.enabled = False
    rejected = complete(output={"results": [{"counts": {marker: "bad"}}]})
    selector = Selector([rejected, rejected], lambda _: None)
    with ConfigLoader.override(cfg):
        result = asyncio.run(
            AgentOperator(selector, record=False).do(fake_device(), "fake", output=TypedOutput)
        )

    assert not result.success
    assert result.answer == "results.0.counts.*: Input should be a valid integer"
    history = [message.model_dump_json() for message in selector.history[-1]]
    assert marker in "\n".join(history)


def test_rejected_custom_validator_exception_text_is_not_echoed(tmp_path, monkeypatch):
    class CustomOutput(BaseModel):
        count: str

        @field_validator("count")
        @classmethod
        def reject(cls, value):
            raise ValueError(f"Cannot accept {value}")

    selected = complete(output={"count": "FAKE_CUSTOM_VALIDATOR_SECRET"})
    result, _, _, _, selector = asyncio.run(
        run(tmp_path, monkeypatch, [selected, selected], [b"A", b"B"], output=CustomOutput)
    )
    assert not result.status.success
    (message,) = selector.history[-1]
    assert "ok=false: count: Value error\n" in message.content


def test_decision_selector_captures_tree_and_reports_change_as_live_context(tmp_path, monkeypatch):
    from mobilerun_agents.agent.action_selector.decision_model.base import (
        Decision,
        DecisionSelector,
    )

    class Model:
        max_options = None
        locates_points = False

        def __init__(self):
            self.requests = []

        async def decide(self, request):
            self.requests.append(request)
            option = next(
                i
                for i, option in enumerate(request.options)
                if option.action.name == ("wait" if len(self.requests) == 1 else "complete")
                and option.action.arguments.get("success", True)
            )
            return Decision(option_index=option)

    model = Model()
    images = [png("red"), png("blue")]
    result, state, _, phone, _ = asyncio.run(
        run(tmp_path, monkeypatch, [], images, selector=DecisionSelector(model), has_tree=True)
    )
    assert result.status.success and phone.captures == 2
    assert all(request.screenshot for request in model.requests)
    assert '"screenshot":' not in state.model_dump_json()
    assert model.requests[0].previous_action is None
    assert model.requests[1].previous_action == "Previous action did not change the screen"
    assert "Screen changed: false" in model.requests[1].memory


@pytest.mark.anyio
async def test_reused_workflow_passes_the_current_registry():
    from mobilerun_agents.agent.action_selector.base import ActionSelector, Selection
    from mobilerun_agents.agent.tools.declarations.decorator import tool
    from mobilerun_agents.agent.tools.registry import ToolRegistry
    from mobilerun_agents.agent.workflows.agent import AgentWorkflow
    from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
    from mobilerun_agents.agent.workflows.resources import RunSession, run_resources
    from mobilerun_agents.config.user_config import ToolsConfig

    class Choose(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            name = "second" if "second" in registry.by_name else "first"
            return Selection(calls=[call(name)])

    @tool
    async def first() -> str:
        """Report first."""
        return "first"

    @tool
    async def second() -> str:
        """Report second."""
        return "second"

    phone = fake_device()

    async def resources(member):
        redactor = Redactor()
        screen = StepScreen(ScreenProvider(phone, redactor=redactor))
        registry = ToolRegistry.from_tools(
            phone, [member], ToolsConfig(), screen=screen, redactor=redactor
        )
        return await run_resources(
            RunSession(phone, screen, registry, None, redactor), Memory.from_defaults()
        )

    manager = await resources(first)
    workflow = AgentWorkflow(Choose(), resource_manager=manager)
    await workflow.run(goal="first", max_steps=1)
    second_resources = await resources(second)
    for name, resource in second_resources.get_all().items():
        await manager.set(name, resource)
    handler = workflow.run(goal="second", max_steps=1)
    await handler
    state = await handler.ctx.store.get_state()
    assert [record.action.name for record in state.actions] == ["second"]


def test_image_is_not_persisted_during_dispatch_and_terminal_guard_does_not_save(
    tmp_path, monkeypatch
):
    from mobilerun_agents.agent.events import Observed

    files_during_write = []
    result, state, events, phone, _ = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [call("write", text="hello")],
            [b"A", b"B"],
            on_write=lambda: files_during_write.append(list(tmp_path.rglob("*.png"))),
            max_steps=1,
        )
    )
    assert files_during_write == [[]]
    assert result.status.reason == "max_steps"
    assert result.status.message == "Stopped: reached the step limit (1)."
    assert state.actions[0].screen_changed is None
    assert '"screenshot":' not in state.model_dump_json()
    assert phone.captures == 2
    assert not list(tmp_path.rglob("*.png"))
    assert [event.step for event in events if isinstance(event, Observed)] == [1]


def test_unchanged_screen_warning_reaches_selector_before_terminal_message(tmp_path, monkeypatch):
    result, _, _, _, selector = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [call("write", text=str(step)) for step in range(5)],
            [],
            has_tree=True,
        )
    )
    (message,) = selector.history[3]
    assert "The screen was unchanged after 3 consecutive steps" in message.content
    assert result.status.reason == "stuck"
    assert result.status.message == "Stopped: screen unchanged for 5 steps."


def test_parallel_taps_can_reach_stop_before_next_selector_turn(tmp_path, monkeypatch):
    from mobilerun_agents.config.user_config import AgentConfig

    result, state, _, _, selector = asyncio.run(
        run(
            tmp_path,
            monkeypatch,
            [[call("tap", x=1, y=2) for _ in range(5)]],
            [],
            has_tree=True,
            config=AgentConfig(parallel_tools=True),
        )
    )

    assert len(selector.history) == 1
    assert [record.step for record in state.actions] == [1] * 5
    assert all(record.ok for record in state.actions)
    assert result.status.reason == "stuck"
    assert result.status.message == "Stopped: repeated the same action 5 times."
