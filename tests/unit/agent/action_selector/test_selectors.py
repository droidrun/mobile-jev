import re
from dataclasses import replace
from io import BytesIO

import pytest
from llama_index.core.base.llms.types import AudioBlock, TextBlock, ToolCallBlock
from llama_index.core.llms import ChatMessage, ChatResponse, ImageBlock
from llama_index.core.memory.memory import DEFAULT_MEMORY_BLOCKS_TEMPLATE
from llama_index.llms.anthropic.utils import messages_to_anthropic_messages
from llama_index.llms.google_genai.utils import prepare_chat_params
from llama_index.llms.openai.utils import to_openai_message_dict, to_openai_responses_message_dict
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.context import ContextItem
from mobilerun.models.screen import ScreenView
from mobilerun.utils.images import resize_image_to_dimensions_with_grid
from mobilerun.utils.redaction import Redactor
from mobilerun_core import Action, ScreenGeometry
from PIL import Image

from mobilerun_agents.agent.action_selector import DecisionSelector
from mobilerun_agents.agent.action_selector.decision_model.base import Decision
from mobilerun_agents.agent.action_selector.decision_model.images import prepare_image
from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.agent.action_selector.llm.calls import InvalidResponse
from mobilerun_agents.agent.action_selector.llm.memory import LlamaIndexPromptMemory
from mobilerun_agents.agent.action_selector.llm.models import Capabilities, NativeToolAPI
from mobilerun_agents.agent.events import Detail, Observed
from mobilerun_agents.agent.logs import ConsoleLog
from mobilerun_agents.agent.memory import read_memory
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.core.state import ActionRecord
from mobilerun_agents.config.user_config import (
    DecisionConfig,
    MemoryConfig,
    MobileConfig,
    ToolsConfig,
)
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, execute_tool, fake_device


def _wait_turn(goal="Test", ui=None):
    device = fake_device()
    registry = ToolRegistry.from_tools(device, (), ToolsConfig(), native_names={"wait"})
    return Turn(
        goal, device=device, registry=registry, snapshot=StepSnapshot(ui=ui or ScreenView())
    )


async def _visual_turn(image, goal="Test", native_names=("tap", "tap_element", "wait")):
    device = fake_device(driver=FakeDriver(screenshot_bytes=image))
    screen = StepScreen(ScreenProvider(device))
    projected = await screen.observe(screenshot=True)
    registry = ToolRegistry.from_tools(
        device, (), ToolsConfig(), native_names=native_names, screen=screen
    )
    return Turn(goal, device=device, registry=registry, snapshot=projected)


@pytest.fixture
def image():
    stream = BytesIO()
    Image.new("RGB", (100, 200)).save(stream, "PNG")
    return stream.getvalue()


@pytest.mark.anyio
@pytest.mark.parametrize("protected", ["secure", "filtered-secure", "tainted"])
@pytest.mark.parametrize("decision", [False, True])
async def test_protected_pixels_do_not_reach_selector(image, protected, decision):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert not any(
                isinstance(block, ImageBlock) for msg in messages for block in msg.blocks
            )

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            assert request.screenshot is None
            return Decision(option_index=0, confidence=1)

    redactor = Redactor()
    driver = FakeDriver(screenshot_bytes=image)
    if protected == "secure":
        driver.ui_tree["a11y_tree"][0]["isPassword"] = True
    async with fake_device(driver=driver) as device:
        if protected == "filtered-secure":
            native = await device.observe(screenshot=True)
            (target,) = native.elements
            device.state_provider = ScriptedStateProvider(
                replace(
                    native, elements=(replace(target, password=True, bounds=None),), raw_state=None
                )
            )
        screen = StepScreen(ScreenProvider(device, redactor=redactor))
        snapshot = await screen.observe(screenshot=True)
        if protected == "filtered-secure":
            assert not snapshot.ui.elements
        if protected == "tainted":
            # Even a snapshot captured before a sensitive action must not be reused.
            redactor.mark_sensitive()
        registry = ToolRegistry.from_tools(
            device, (), ToolsConfig(), native_names={"wait"}, screen=screen
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        await turn.select(DecisionSelector(Model()) if decision else Chat())


@pytest.mark.anyio
@pytest.mark.parametrize("normalized", [False, True])
async def test_model_grid_is_drawn_at_final_pixel_dimensions(image, normalized):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            (block,) = [b for b in messages[-1].blocks if isinstance(b, ImageBlock)]
            with block.resolve_image() as stream:
                assert stream.read() == resize_image_to_dimensions_with_grid(
                    image, 50, 100, divisions=0 if normalized else 10
                )

    turn = await _visual_turn(image)
    selector = Chat()
    selector._image_limits = Capabilities(max_image_side=100, normalized_coords=normalized)
    await turn.select(selector)


@pytest.mark.anyio
@pytest.mark.parametrize("clickable, secure", [(None, False), (False, False), (False, True)])
@pytest.mark.parametrize("path", ["decision", "llm", "dispatch"])
async def test_indexed_tap_eligibility_agrees_between_selectors_and_dispatch(
    clickable, secure, path
):
    expected = clickable is None

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return True

        async def _achat(self, messages, **kwargs):
            names = {tool.metadata.get_name() for tool in kwargs["tools"]}
            assert ("tap_element" in names) is expected

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            assert (
                any(option.action.name == "tap_element" for option in request.options) is expected
            )
            return Decision(option_index=0, confidence=1)

    driver = FakeDriver()
    if clickable is not None:
        driver.ui_tree["a11y_tree"][0].update(isClickable=clickable, isLongClickable=True)
    if secure:
        driver.ui_tree["a11y_tree"][0]["isPassword"] = True
    async with fake_device(driver=driver, hitl_gate=lambda *_: True) as device:
        screen = StepScreen(ScreenProvider(device))
        snapshot = await screen.observe()
        (row,) = snapshot.ui.elements
        registry = ToolRegistry.from_tools(device, [], ToolsConfig(), screen=screen)
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        if path == "decision":
            await turn.select(DecisionSelector(Model(), "off"))
        elif path == "llm":
            await turn.select(Chat("off"))
        else:
            result = await execute_tool(turn, "tap_element", index=row.index)
            assert result.success is expected
            assert any(name == "tap" for name, *_ in driver.calls) is expected


@pytest.mark.anyio
async def test_executor_request_renders_default_memory_order():
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            system, memory, step = messages
            assert [message.role for message in messages] == ["system", "user", "user"]
            assert "Mobilerun" in system.content
            assert re.findall(r"^<(\w+)>$", memory.content, re.M) == [
                "memory",
                "setup",
                "goal",
                "last_step",
                "app_cards",
            ]
            assert "Inbox (current observation)" not in memory.content
            assert "Inbox (current observation)" in step.content
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=('<function_calls><invoke name="wait"></invoke></function_calls>'),
                )
            )

    phone = {"packageName": "com.google.android.gm", "activityName": "Inbox"}
    turn = _wait_turn(
        "Find order", ScreenView(formatted_text="Inbox (current observation)", phone_state=phone)
    )
    before = StepSnapshot(ui=ScreenView(formatted_text="Previous inbox", phone_state=phone))
    turn.state.actions = [
        ActionRecord(
            step=step,
            action=Action("wait", {}, "tool"),
            call_id=str(step),
            ok=True,
            summary="Waited",
            before=before,
            screen_changed=True,
        )
        for step in (1, 2)
    ]
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    try:
        assert (await turn.select(Chat("off"))).calls[0].tool_name == "wait"
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
async def test_llm_replays_text_turns_without_images_or_unmatched_native_calls(image):
    requests = []

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return True

        async def _achat(self, messages, **kwargs):
            requests.append(messages)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    blocks=[
                        TextBlock(text=f"Thought {len(requests)}"),
                        ToolCallBlock(tool_name="wait", tool_call_id="provider-id", tool_kwargs={}),
                    ],
                )
            )

    turn = await _visual_turn(image, "Find order", native_names={"wait"})
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    try:
        for step in (1, 2, 3):
            turn.state.repair = f"Screen hint {step}"
            selection = await turn.select(Chat())
            assert selection.chat_turn is not None
            await LlamaIndexPromptMemory(turn.memory).commit(
                selection.chat_turn, enforce_budget=False
            )
        stored = await read_memory(turn.memory, turn.ctx)
        assert [msg.role for msg in stored] == ["user", "assistant"] * 3
        assert [msg.content for msg in stored[1::2]] == [
            "Thought 1\nwait({})",
            "Thought 2\nwait({})",
            "Thought 3\nwait({})",
        ]
        assert all(f"Screen hint {step}" in msg.content for step, msg in enumerate(stored[::2], 1))
        assert all(isinstance(block, TextBlock) for msg in stored for block in msg.blocks)

        system, user1, assistant1, user2, assistant2, current = requests[2]
        assert "<goal>" in user2.content and "Find order" in user2.content
        assert "Screen hint 1" in user1.content and "Screen hint 2" in user2.content
        assert isinstance(current.blocks[-1], ImageBlock)
        assert all(isinstance(block, TextBlock) for msg in requests[2][:-1] for block in msg.blocks)
        for message in (assistant1, assistant2):
            expected = message.content
            assert to_openai_message_dict(message) == {"role": "assistant", "content": expected}
            assert to_openai_responses_message_dict(message) == {
                "role": "assistant",
                "content": expected,
            }
        anthropic, _ = messages_to_anthropic_messages(requests[2])
        assert anthropic[1]["content"] == [{"type": "text", "text": "Thought 1\nwait({})"}]
        _, gemini, uploads = await prepare_chat_params("gemini-2.5-flash", requests[2], "inline")
        assert not uploads
        assert gemini["history"][1].role == "model"
        assert gemini["history"][1].parts[0].text == "Thought 1\nwait({})"
        assert system.role == "system"
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
async def test_llm_keeps_native_media_from_configured_memory():
    audio = AudioBlock(url="https://example.test/recording.wav")

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert messages[-2].blocks == [TextBlock(text="Reference audio"), audio]
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content='<function_calls><invoke name="wait"></invoke></function_calls>',
                )
            )

    turn = _wait_turn()
    turn.memory.aget.return_value = [
        ChatMessage(role="user", blocks=[TextBlock(text="Reference audio"), audio])
    ]
    assert (await turn.select(Chat("on"))).calls[0].tool_name == "wait"


@pytest.mark.anyio
async def test_llm_chat_history_does_not_store_sensitive_inputs():
    declared = "fake-declared-secret"

    @tool(sensitive_parameters=frozenset({"text"}))
    async def write_private(text: str) -> None:
        """Write a private value."""

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"Using {declared}. <function_calls>"
                        f'<invoke name="write_private"><parameter name="text">{declared}'
                        "</parameter></invoke></function_calls>"
                    ),
                )
            )

    turn = _wait_turn()
    turn.registry = turn.registry.with_tools([write_private])
    turn.state.repair = f"Never retain {declared}"
    memory = RunMemory.for_executor(MobileConfig(), "android")
    turn.memory = memory
    try:
        selected = await turn.select(Chat("off"))
        assert selected.calls[0].tool_kwargs == {"text": declared}
        assert await memory.aget_all() == []
        assert selected.chat_turn is not None
        assert selected.chat_turn.assistant == "write_private"
        assert selected.chat_turn.user == "***"
    finally:
        await memory.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("opaque", [True, False], ids=["opaque-screen", "type-secret"])
async def test_sensitive_turn_keeps_call_names_only(opaque):
    marker = "fake-unrecognized-sensitive-value"
    ui = ScreenView(formatted_text=marker)
    device = fake_device()
    if opaque:
        ui._mask_projection = lambda _: True
        name, parameter = "type", "text"
        extensions = ()
    else:
        name, parameter = "vault__type_secret_work", "text"
        extensions = (DictCredentials({"work": "fake-vault-secret"}, device=device),)
    typed = f'<invoke name="type"><parameter name="{parameter}">{marker}</parameter></invoke>'
    calls = typed if opaque else f'<invoke name="{name}"></invoke>{typed}'
    registry = ToolRegistry.from_tools(
        device, (), ToolsConfig(), extensions=extensions, native_names={"type"}
    )
    turn = Turn(device=device, registry=registry, snapshot=StepSnapshot(ui=ui))

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"Saw {marker}. <function_calls>{calls}</function_calls>",
                )
            )

    memory = RunMemory.for_executor(MobileConfig(), "android")
    turn.memory = memory
    try:
        selection = await turn.select(Chat("off"))
        assert selection.calls[-1].tool_kwargs == {parameter: marker}
        assert selection.chat_turn is not None
        assert [selection.chat_turn.user, selection.chat_turn.assistant] == [
            "***",
            name if opaque else f"{name}\ntype",
        ]
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_chat_history_evicts_oldest_turns_using_configured_token_share():
    config = MobileConfig(
        memory=MemoryConfig.model_validate(
            {
                "token_limit": 20,
                "chat_history_ratio": 0.45,
                "executor": {"blocks": []},
            }
        )
    )
    memory = RunMemory.for_executor(config, "android")
    memory.tokenizer_fn = str.split
    memory.token_flush_size = 1
    try:
        for step in (1, 2, 3):
            await memory.aput_messages(
                [
                    ChatMessage(role="user", content=f"screen {step}"),
                    ChatMessage(role="assistant", content=f"thought {step}"),
                ]
            )
        assert [msg.content for msg in await memory.aget()] == [
            "screen 2",
            "thought 2",
            "screen 3",
            "thought 3",
        ]
    finally:
        await memory.aclose()


@pytest.mark.parametrize(
    "vision,has_tree,has_image", [("off", True, False), ("on", True, True), ("only", False, True)]
)
@pytest.mark.anyio
async def test_jev_builds_request_from_observation_registry_and_memory(
    vision, has_tree, has_image, image
):
    class Model:
        max_options = None
        locates_points = True

        async def decide(self, request):
            assert (request.state is not None) is has_tree
            assert (request.screenshot is not None) is has_image
            if has_image:
                assert Image.open(BytesIO(request.screenshot)).size == (100, 200)
            assert request.goal == "Use battery"
            assert request.memory == "checked settings"
            assert "retry here" in request.previous_action
            assert "63" in request.previous_action
            assert ("tap_element" in request.registry) is has_tree
            assert ("tap" in request.registry) is has_image
            return Decision(
                option_index=next(
                    i for i, option in enumerate(request.options) if option.action.name == "wait"
                )
            )

    turn = await _visual_turn(image, "Use battery")
    turn.state.repair = "retry here"
    turn.state.current.device_context = [
        ContextItem(source="battery", kind="status", data={"level": 63})
    ]
    turn.memory.aget.return_value = [
        ChatMessage(
            role="user",
            blocks=[
                TextBlock(text="checked settings"),
                ImageBlock(image=image),
            ],
        )
    ]
    result = await turn.select(DecisionSelector(Model(), vision=vision))
    turn.memory.aget.assert_awaited_once_with(state=turn.state)
    assert result.calls[0].tool_name == "wait"


@pytest.mark.parametrize(
    "vision,tool,has_image",
    [("off", "tap_element", False), ("on", "tap_element", True), ("only", "tap", True)],
)
@pytest.mark.anyio
async def test_llm_uses_vision_specific_inputs_and_tools(vision, tool, has_image, image):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert any(isinstance(block, ImageBlock) for block in messages[-1].blocks) is has_image
            assert ("screen" in messages[-1].content) is (vision != "only") or has_image
            assert messages[-2].content == "checked settings"
            assert [message.role for message in messages] == ["system", "user", "user"]
            assert "retry here" in messages[-1].content
            assert "63" in messages[-1].content
            assert any(isinstance(block, ImageBlock) for block in messages[-2].blocks) is has_image
            args = (
                '<parameter name="index">1</parameter>'
                if tool == "tap_element"
                else '<parameter name="x">20</parameter><parameter name="y">40</parameter>'
            )
            text = f'<function_calls><invoke name="{tool}">{args}</invoke></function_calls>'
            return ChatResponse(message=ChatMessage(role="assistant", content=text))

    turn = await _visual_turn(image)
    turn.state.repair = "retry here"
    turn.state.current.device_context = [
        ContextItem(source="battery", kind="status", data={"level": 63})
    ]
    turn.memory.aget.return_value = [
        ChatMessage(
            role="user",
            blocks=[
                TextBlock(text="checked settings"),
                ImageBlock(image=image),
            ],
        )
    ]
    result = await turn.select(Chat(vision))
    turn.memory.aget.assert_awaited_once_with(state=turn.state)
    assert result.calls[0].tool_name == tool


@pytest.mark.anyio
@pytest.mark.parametrize(
    "native_names, normalized, max_side, expected, size",
    [
        pytest.param(
            {"tap_element"}, True, None, {"tap_element"}, "100x200", id="normalized-index-only"
        ),
        pytest.param(
            {"tap_element"}, False, 100, {"tap_element"}, "50x100", id="resized-index-only"
        ),
        pytest.param(
            {"tap", "tap_element"},
            True,
            None,
            {"tap", "tap_element"},
            "100x200",
            id="normalized-both",
        ),
        pytest.param({"tap_element"}, False, None, {"tap_element"}, "100x200", id="index-only"),
        pytest.param(
            {"tap", "tap_element"}, False, None, {"tap", "tap_element"}, "100x200", id="both"
        ),
    ],
)
async def test_screen_guidance_matches_offered_tools(
    image, native_names, normalized, max_side, expected, size
):
    class Chat(LLMSelector):
        def __init__(self):
            super().__init__()
            self._image_limits = Capabilities(normalized_coords=normalized, max_image_side=max_side)

        @property
        def supports_native_tool_calls(self):
            return True

        async def _achat(self, messages, **kwargs):
            offered = {tool.metadata.get_name() for tool in kwargs["tools"]}
            assert offered == {*expected, "complete"}
            screen = messages[-1].content
            assert f"The screenshot is {size}." in screen
            assert "1. EditText" in screen
            if normalized or max_side:
                assert "(10,20,30,40)" not in screen
                assert "labeled coordinate grid" not in screen
            assert ("For coordinate tools," in screen) is ("tap" in expected)
            assert ("Use element indices for indexed tools." in screen) is (
                "tap_element" in expected
            )
            if "tap" in expected:
                assert (
                    "use 0–1000 on each axis" if normalized else "use pixels in this image"
                ) in screen
            return None

    turn = await _visual_turn(image, native_names=native_names)
    await turn.select(Chat())


@pytest.mark.anyio
@pytest.mark.parametrize("api", ["responses", "chat_completions", "anthropic", "gemini"])
async def test_native_requests_keep_system_text_and_prior_image_in_supported_roles(api, image):
    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self) -> bool:
            return True

        @property
        def native_tool_api(self) -> NativeToolAPI:
            return api

        async def _achat(self, messages, **kwargs):
            system, memory, step = messages
            assert [message.role for message in messages] == ["system", "user", "user"]
            assert "previous action" in system.content
            assert all(isinstance(block, TextBlock) for block in system.blocks)
            assert memory.blocks == [previous_image]
            assert step.content and any(isinstance(block, ImageBlock) for block in step.blocks)
            assert kwargs["tool_required"] is (api == "responses")
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    blocks=[
                        ToolCallBlock(tool_name="wait", tool_call_id="reply", tool_kwargs={}),
                    ],
                )
            )

    previous_image = ImageBlock(image=image)
    turn = await _visual_turn(image, native_names={"wait"})
    turn.memory.aget.return_value = [
        ChatMessage(
            role="system",
            blocks=[
                TextBlock(text="previous action"),
                previous_image,
            ],
        )
    ]
    assert (await turn.select(Chat())).calls[0].tool_name == "wait"


@pytest.mark.anyio
async def test_llm_rejects_tool_excluded_by_vision(image):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            reply = '<function_calls><invoke name="tap"><parameter name="x">20</parameter><parameter name="y">40</parameter></invoke></function_calls>'
            return ChatResponse(message=ChatMessage(role="assistant", content=reply))

    with pytest.raises(InvalidResponse):
        turn = await _visual_turn(image, native_names={"tap"})
        await turn.select(Chat("off"))


def test_typesafe_image_limits_and_coverage(image):
    data, coverage = prepare_image(image, DecisionConfig())
    with Image.open(BytesIO(data)) as padded:
        assert padded.width >= 280
        assert padded.height >= 280
    assert 0 < coverage[0] <= 1 and 0 < coverage[1] <= 1


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["llm", "jev"])
@pytest.mark.parametrize("level", ["DEBUG", "INFO"])
async def test_selector_reports_only_debug_memory(kind, level, caplog):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            return None

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            return None

    class DiagnosticMemory:
        memory_blocks = [type("Goal", (), {"name": "goal"})()]
        token_limit = 24000
        estimated = False

        async def aget(self, **kwargs):
            return history

        def _estimate_token_count(self, messages):
            self.estimated = True
            return 1900

    history = DEFAULT_MEMORY_BLOCKS_TEMPLATE.format_messages(
        memory_blocks=[("goal", [TextBlock(text="Find order\nfull block second line")])]
    )
    caplog.set_level(level, logger="mobilerun_agents.agent.logs.console")
    turn = _wait_turn()
    turn.memory = DiagnosticMemory()
    await turn.select(Chat("off") if kind == "llm" else DecisionSelector(Model(), vision="off"))
    details = [e for e in turn.events if isinstance(e, Detail) and e.section == "memory"]
    if level == "INFO":
        assert not details
        assert not turn.memory.estimated
        return

    (detail,) = details
    assert "Find order\nfull block second line" in detail.text
    console = ConsoleLog(lambda text: text)
    console.event(Observed(step=31))
    console.event(detail)
    (compact,) = [message for message in caplog.messages if "memory: " in message]
    assert "1.9k/24k tokens · blocks: goal(2 lines)" in compact
    assert len(compact.splitlines()) <= 6
    assert "goal: Find order" in compact
    assert "full block second line" not in compact
    assert "msgs" not in compact


@pytest.mark.anyio
@pytest.mark.parametrize("selector_kind", ["llm", "decision"])
async def test_lazy_vision_replaces_tree_and_bound_snapshot_before_selection(image, selector_kind):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert "Second" in messages[-1].content and "First" not in messages[-1].content
            assert any(type(block) is ImageBlock for block in messages[-1].blocks)
            return None

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            assert (
                "Second" in request.state.formatted_text
                and "First" not in request.state.formatted_text
            )
            assert Image.open(BytesIO(request.screenshot)).size == (100, 200)
            return None

    driver = FakeDriver(screenshot_bytes=image)
    async with fake_device(driver=driver) as device:
        row = driver.ui_tree["a11y_tree"][0]
        row["text"] = "First"
        first = await device.observe(screenshot=False)
        row["text"] = "Second"
        second = await device.observe(screenshot=True)
        device.state_provider = ScriptedStateProvider(first, second)
        screen = StepScreen(ScreenProvider(device))
        snapshot = await screen.observe(screenshot=False)
        registry = ToolRegistry.from_tools(device, (), ToolsConfig(), screen=screen)
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        await turn.select(Chat() if selector_kind == "llm" else DecisionSelector(Model()))
        assert "Second" in turn.state.current.ui.formatted_text
        assert screen.current(turn.state.current) is not None
        assert screen.current(snapshot) is None


@pytest.mark.anyio
@pytest.mark.parametrize("normalized,model_x,model_y", [(False, 20, 40), (True, 200, 200)])
async def test_llm_can_use_bound_tree_coordinates_when_screenshot_is_unavailable(
    normalized, model_x, model_y
):
    from mobilerun.core.screen import ScreenOptions

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert all(type(block) is not ImageBlock for block in messages[-1].blocks)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f'<function_calls><invoke name="tap"><parameter name="x">{model_x}</parameter>'
                        f'<parameter name="y">{model_y}</parameter></invoke></function_calls>'
                    ),
                )
            )

    driver = FakeDriver(supported={"tap", "get_ui_tree"})
    async with fake_device(driver=driver) as device:
        screen = StepScreen(ScreenProvider(device, options=ScreenOptions(normalized=normalized)))
        snapshot = await screen.observe(screenshot=False)
        registry = ToolRegistry.from_tools(device, (), ToolsConfig(), screen=screen)
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        [call] = (await turn.select(Chat())).calls
        assert call.tool_kwargs == {"x": 20, "y": 40}


@pytest.mark.anyio
async def test_llm_excludes_native_coordinates_without_input_extent(image):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert any(type(block) is ImageBlock for block in messages[-1].blocks)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        '<function_calls><invoke name="tap"><parameter name="x">10</parameter>'
                        '<parameter name="y">20</parameter></invoke></function_calls>'
                    ),
                )
            )

    driver = FakeDriver(screenshot_bytes=image)
    async with fake_device(driver=driver) as device:
        captured = await device.observe(screenshot=True)
        no_extent = replace(captured, geometry=ScreenGeometry((100, 200), None))
        device.state_provider = ScriptedStateProvider(no_extent)
        screen = StepScreen(ScreenProvider(device))
        snapshot = await screen.observe(screenshot=True)
        assert snapshot.ui.geometry.input_size is None
        registry = ToolRegistry.from_tools(device, (), ToolsConfig(), screen=screen)
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        with pytest.raises(InvalidResponse):
            await turn.select(Chat())
