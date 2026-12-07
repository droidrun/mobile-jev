"""Build the chat request and validate the reply before exposing native calls."""

import asyncio
import json
from abc import abstractmethod
from typing import Any
from uuid import uuid4

from llama_index.core.base.llms.types import ChatMessage, ChatResponse, ImageBlock, TextBlock
from llama_index.core.memory import Memory
from llama_index.core.tools import ToolSelection
from mobilerun_core import AsyncDevice
from workflows import Context

from mobilerun_agents.agent.action_selector.base import (
    ActionSelector,
    NativeToolAPI,
    Selection,
)
from mobilerun_agents.agent.logs.memory import report_memory
from mobilerun_agents.agent.memory import read_memory
from mobilerun_agents.agent.tools.atomic import is_native_tool
from mobilerun_agents.agent.tools.helpers import coordinate_pairs, visual_tool_names
from mobilerun_agents.agent.tools.helpers.elements import tap_eligible
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.state import AgentState
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import AgentConfig, Vision

from .calls import InvalidResponse
from .image import ModelImage
from .models import Capabilities
from .parsing import (
    ToolCallParseResult,
    ToolCallParseStatus,
    coerce_arguments,
    parse_native_tool_calls,
    parse_tool_calls_detailed,
)


class LLMSelector(ActionSelector):
    @property
    def supports_native_tool_calls(self) -> bool:
        return False

    @property
    def native_tool_api(self) -> NativeToolAPI:
        return "responses"

    def __init__(self, vision: Vision = "on", config: AgentConfig | None = None) -> None:
        self.vision = vision
        self._image_limits = Capabilities()
        self._config = config

    @property
    def config(self) -> AgentConfig:
        return self._config if self._config is not None else ConfigLoader.load().agent

    @config.setter
    def config(self, config: AgentConfig) -> None:
        self._config = config

    async def select(
        self, ctx: Context[AgentState], device: AsyncDevice, memory: Memory, registry: ToolRegistry
    ) -> Selection:
        state = await ctx.store.get_state()
        snapshot = state.current
        if snapshot is None:
            raise ValueError("Selection requires a current observation")
        snapshot, live = await self._selection_screen(
            ctx, snapshot, registry, vision=self.vision != "off"
        )
        ui = snapshot.ui
        coordinates, indexed = visual_tool_names(
            member for member in registry.tools() if is_native_tool(member)
        )
        exclude: set[str] = set()
        vision_screen = live if self.vision != "off" else None
        image = await asyncio.to_thread(
            ModelImage.from_screen,
            vision_screen,
            self._image_limits,
        )
        screenshot_only = self.vision == "only" or not device.state_provider.tree_supported
        geometry = image.geometry
        if (
            vision_screen is None
            or geometry.input_size is None
            or (image.data is None and (screenshot_only or not ui.elements))
        ):
            exclude |= coordinates
        if screenshot_only or not ui.elements or live is None:
            exclude |= indexed
        tap_indices = {
            row.index for row in ui.elements if tap_eligible(row, ui.geometry.input_size)
        }
        if not tap_indices:
            exclude.add("tap_element")
        tools = registry.tools(exclude)
        by_name = {member.metadata.get_name(): member for member in tools}
        config = self.config
        decision = config.decision
        system = render_prompt(
            config.system_prompt,
            platform=device.info().platform,
            native_tools=self.supports_native_tool_calls,
            parallel_tools=config.parallel_tools,
            screenshot_only=screenshot_only,
            vision=image.data is not None,
            tool_descriptions="\n".join(
                f"{n}: {a.metadata.description} "
                f"{json.dumps(a.metadata.get_parameters_dict(), ensure_ascii=False)}"
                for n, a in by_name.items()
            ),
            available_tools=set(by_name),
        )
        screen = "" if screenshot_only else ui.formatted_text
        if non_targets := {f"{row.index}." for row in ui.elements if row.index not in tap_indices}:
            screen = "\n".join(
                f"- {line.partition(' ')[2]}" if line.partition(" ")[0] in non_targets else line
                for line in screen.split("\n")
            )
        if (
            image.data is not None
            and geometry != ui.geometry
            and not screenshot_only
            and ui.elements
        ):
            # Keep indices and labels but omit bounds from the other coordinate space.
            lines = ["Current UI elements (bounds omitted):"]
            for row in ui.elements:
                label = (
                    ""
                    if ui.opaque
                    else " ".join(
                        part
                        for part in (
                            row.class_name,
                            row.resource_id,
                            f"isChecked={row.checked}" if row.checked is not None else "",
                            row.label,
                        )
                        if part
                    )
                )
                prefix = f"{row.index}." if row.index in tap_indices else "-"
                lines.append(f"{prefix} {label or '***'}")
            screen = "\n".join(lines)
        if image.data:
            width, height = geometry.model_size or geometry.input_size or (0, 0)
            screen = render_prompt(
                "assets/prompts/llm/model_screen.jinja2",
                state=screen,
                screenshot_only=screenshot_only,
                width=width,
                height=height,
                normalized=geometry.normalized,
                has_coordinate_tools=bool(coordinates.intersection(by_name)),
                has_indexed_tools=bool(indexed.intersection(by_name)),
            )
        text = render_prompt(
            decision.llm_request_prompt,
            state=screen,
            device_context=snapshot.model_dump(mode="json", include={"device_context"})[
                "device_context"
            ],
            repair=state.repair,
        )
        text = text or "Current screen unavailable."
        if previous := self._previous_action_feedback(state):
            text = f"{previous}\n{text}"
        user = ChatMessage(role="user", content=text)
        if image.data:
            user.blocks.append(ImageBlock(image=image.data))
        context = await read_memory(memory, ctx)
        if self.vision == "off":
            context = [
                ChatMessage(role=message.role, content=message.content) for message in context
            ]
        report_memory(ctx, memory, context, selector="llm")
        system_message = ChatMessage(role="system", content=system)
        if context and context[0].role == "system":
            # Native adapters expect a single textual system message. Prior-screen
            # images must stay in user content, before the current observation.
            images = []
            for block in context[0].blocks:
                match block:
                    case TextBlock():
                        system_message.blocks.append(block)
                    case ImageBlock():
                        images.append(block)
            context = context[1:]
            if images:
                context.insert(0, ChatMessage(role="user", blocks=images))
        kwargs: dict[str, Any] = {
            "stream": config.streaming,
            "timeout": decision.timeout,
            "log_response": not registry.has_sensitive,
        }
        if self.supports_native_tool_calls:
            kwargs.update(
                tools=tools,
                allow_parallel_tool_calls=config.parallel_tools,
                tool_required=self.native_tool_api == "responses",
            )
        response = await self._achat([system_message, *context, user], **kwargs)
        if response is None:
            return Selection()
        parsed = self._parse(response)
        error = render_prompt(decision.invalid_arguments_prompt)
        if parsed.status is ToolCallParseStatus.MALFORMED or not parsed.calls:
            raise InvalidResponse(error)
        calls: list[ToolSelection] = []
        for call in parsed.calls:
            name = call.action.name
            member = by_name.get(name)
            try:
                if member is None or call.error:
                    raise ValueError
                argument_schema = member.metadata.get_parameters_dict()
                fields = argument_schema.get("properties", {}).keys()
                typed_output = name == "complete" and "output" in fields
                if typed_output:
                    # Decode the container here; the workflow owns validation of its contents.
                    argument_schema["properties"] = {
                        **argument_schema["properties"],
                        "output": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                    }
                arguments = coerce_arguments(
                    argument_schema,
                    call.action.arguments,
                    textual=not self.supports_native_tool_calls,
                )
                if arguments.keys() - fields:
                    raise ValueError
                if name == "tap_element" and arguments.get("index") not in tap_indices:
                    raise ValueError
                dispatch_arguments = (
                    {key: value for key, value in arguments.items() if key != "output"}
                    if typed_output
                    else arguments
                )
                call_id = call.call_id or f"call_{uuid4().hex}"
                if (
                    registry.validate(
                        ToolSelection(
                            tool_id=call_id, tool_name=name, tool_kwargs=dispatch_arguments
                        )
                    )
                    is not None
                ):
                    raise ValueError
                if name in coordinates:
                    for x, y in coordinate_pairs(fields):
                        px, py = arguments.get(x), arguments.get(y)
                        if px is None or py is None:
                            continue
                        if type(px) is not int or type(py) is not int:
                            raise ValueError("Expected integer coordinates")
                        arguments[x], arguments[y] = geometry.to_device(px, py)
            except (KeyError, ValueError, TypeError):
                raise InvalidResponse(error) from None
            calls.append(
                ToolSelection(
                    tool_id=call_id,
                    tool_name=name,
                    tool_kwargs=arguments,
                )
            )
        if not config.parallel_tools and len(calls) != 1:
            raise InvalidResponse(error)
        thought = parsed.thought or None
        safe_calls, safe_thought = registry.redact_selection(calls, thought)
        sensitive = (
            registry.sensitive_seen
            or ui.opaque
            or any(registry.is_sensitive_choice(call.tool_name) for call in calls)
        )
        # Replay calls as text: no provider-specific tool IDs, thinking blocks, or
        # unmatched native calls. Persist a fresh user message, not the live image
        # or one-turn verification feedback injected into context.
        if sensitive:
            assistant = [call.tool_name for call in safe_calls]
        else:
            assistant = [safe_thought] if safe_thought else []
            assistant.extend(
                f"{call.tool_name}({json.dumps(call.tool_kwargs, ensure_ascii=False)})"
                for call in safe_calls
            )
        return Selection(
            calls=calls,
            thought=thought,
            chat_turn=(
                ChatMessage(
                    role="user",
                    content="***" if sensitive else registry.redactor.redact(text),
                ),
                ChatMessage(role="assistant", content="\n".join(assistant)),
            ),
        )

    @abstractmethod
    async def _achat(self, messages: list[ChatMessage], **kwargs: Any) -> ChatResponse | None: ...

    def _parse(self, response: ChatResponse) -> ToolCallParseResult:
        if self.supports_native_tool_calls:
            return self._native_calls(response)
        return parse_tool_calls_detailed(response.message.content or "")

    def _native_calls(self, response: ChatResponse) -> ToolCallParseResult:
        return parse_native_tool_calls(response.message)
