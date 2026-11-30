from typing import Any

from llama_index.core.base.llms.types import ChatMessage, ContentBlock, TextBlock
from llama_index.core.prompts import RichPromptTemplate


class BlockPrompt(RichPromptTemplate):
    def __init__(self) -> None:
        super().__init__(template_str="", template_vars=["memory_blocks"])

    def format_messages(self, llm: Any = None, **kwargs: Any) -> list[ChatMessage]:
        # The default template eagerly opens path images through Banks, whose
        # media root doesn't include the run's configurable screenshot folder.
        lines = ["<memory>"]
        media: list[ContentBlock] = []
        for name, blocks in kwargs["memory_blocks"]:
            lines.append(f"<{name}>")
            for block in blocks:
                match block:
                    case TextBlock(text=text):
                        lines.append(text)
                    case _:
                        media.append(block)
            lines.append(f"</{name}>")
        lines.append("</memory>")
        return [ChatMessage(role="user", blocks=[TextBlock(text="\n".join(lines)), *media])]
