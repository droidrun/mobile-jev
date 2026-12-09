"""Translate run memory at the LlamaIndex boundary."""

from typing import Literal

from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from llama_index.core.memory import Memory
from mobilerun.utils.redaction import redact

from mobilerun_agents.agent.logs.memory import report_memory
from mobilerun_agents.agent.memory import read_memory
from mobilerun_agents.agent.models.selection import ChatTurn
from mobilerun_agents.agent.models.turn import (
    PromptAttachment,
    PromptImage,
    PromptMessage,
    TurnContext,
)
from mobilerun_agents.agent.utils.llama_index.messages import NATIVE_BLOCK_FORMAT
from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState


class LlamaIndexPromptMemory:
    def __init__(self, source: Memory, next_codes: list[str] | None = None) -> None:
        self._source = source
        self._next_codes = next_codes

    async def read(
        self,
        ctx: TurnContext[AgentState | PlanningState],
        *,
        vision: bool = True,
        selector: Literal["jev", "llm"] | None = None,
    ) -> list[PromptMessage]:
        messages = await read_memory(self._source, ctx)
        if not vision and selector == "llm":
            messages = [ChatMessage(role=msg.role, content=msg.content) for msg in messages]
        if selector is not None:
            report_memory(ctx, self._source, messages, selector=selector)
        prompt = []
        for message in messages:
            blocks: list[str | PromptImage | PromptAttachment] = []
            for block in message.blocks:
                match block:
                    case TextBlock(text=text):
                        blocks.append(text)
                    case ImageBlock() if vision:
                        blocks.append(
                            PromptImage(
                                data=block.model_dump()["image"],
                                path=block.path,
                                url=str(block.url) if block.url is not None else None,
                                mime_type=block.image_mimetype,
                                detail=block.detail,
                            )
                        )
                    case _ if vision:
                        blocks.append(PromptAttachment(NATIVE_BLOCK_FORMAT, block.model_dump()))
            prompt.append(PromptMessage(message.role.value, tuple(blocks)))
        if self._next_codes:
            codes = ", ".join(dict.fromkeys(self._next_codes))
            prompt.append(PromptMessage("user", (f"Verification codes: {codes}",)))
        return prompt

    async def commit(self, turn: ChatTurn, *, enforce_budget: bool) -> None:
        # LlamaIndex retains a single oversized turn by design. Don't admit
        # one when the model has a known context limit.
        source = self._source
        user, assistant = redact(turn.user), redact(turn.assistant)
        if enforce_budget and (
            len(source.tokenizer_fn(user)) + len(source.tokenizer_fn(assistant))
            > source.token_limit * source.chat_history_token_ratio
        ):
            return
        await source.aput_messages(
            [
                ChatMessage(role="user", content=user),
                ChatMessage(role="assistant", content=assistant),
            ]
        )
