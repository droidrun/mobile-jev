"""LlamaIndex transport and usage accounting for the shared LLM pipeline."""

from typing import Any

from llama_index.core.base.llms.types import ChatMessage, ChatResponse
from llama_index.core.constants import DEFAULT_CONTEXT_WINDOW
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import LLM
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai_like import OpenAILike, OpenAILikeResponses
from mobilerun_core import Action

from mobilerun_agents.agent.action_selector.base import NativeToolAPI
from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.config.user_config import AgentConfig, Vision

from .calls import achat
from .factory import adapter_capabilities
from .models import Capabilities
from .parsing import ToolCall, ToolCallParseResult, ToolCallParseStatus


class LlamaIndexLLMSelector(LLMSelector):
    def __init__(
        self,
        llm: LLM,
        vision: Vision = "on",
        supports_native: bool | None = None,
        native_tool_api: NativeToolAPI | None = None,
        image_limits: Capabilities | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(vision, config)
        self.llm = llm
        window: int | None
        match llm:
            case Ollama():
                # Reading metadata can query the server if the window is unset.
                window = llm.context_window
            case GoogleGenAI() if llm.context_window is not None:
                window = llm.context_window if "context_window" in llm.model_fields_set else None
            case OpenAILike() | OpenAILikeResponses():
                window = llm.context_window if "context_window" in llm.model_fields_set else None
            case _:
                window = llm.metadata.context_window
                if window == DEFAULT_CONTEXT_WINDOW:
                    window = None
        if window is not None and window > 0:
            # Leave at least a quarter for system instructions, tools, screen and output.
            self.memory_token_limit = max(1, window * 3 // 4)
        capabilities = adapter_capabilities(llm)
        self._image_limits = image_limits or capabilities
        declared = native_tool_api or capabilities.tool_call_format
        if supports_native and declared is None:
            from llama_index.llms.anthropic import Anthropic

            match llm:
                case Anthropic():
                    declared = "anthropic"
                case GoogleGenAI():
                    declared = "gemini"
        self._supports_native_tool_calls = (
            declared is not None if supports_native is None else supports_native
        )
        self._native_tool_api = native_tool_api or declared or "responses"

    @property
    def supports_native_tool_calls(self) -> bool:
        return self._supports_native_tool_calls

    @property
    def native_tool_api(self) -> NativeToolAPI:
        return self._native_tool_api

    async def _achat(self, messages: list[ChatMessage], **kwargs: Any) -> ChatResponse | None:
        return await achat(self.llm, messages, **kwargs)

    def _native_calls(self, response: ChatResponse) -> ToolCallParseResult:
        if self.native_tool_api in {"responses", "chat_completions"}:
            return super()._native_calls(response)
        match self.llm:
            case FunctionCallingLLM() as llm:
                try:
                    calls = llm.get_tool_calls_from_response(response)
                except (KeyError, TypeError, ValueError):
                    return ToolCallParseResult("", [], ToolCallParseStatus.MALFORMED)
                return ToolCallParseResult(
                    response.message.content or "",
                    [
                        ToolCall(Action(c.tool_name, c.tool_kwargs, "tool"), call_id=c.tool_id)
                        for c in calls
                    ],
                    ToolCallParseStatus.VALID,
                )
            case _:
                raise TypeError("Native extraction requires a function-calling adapter")
