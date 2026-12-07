"""Remove newly recognized secrets from the run's chat store before replay."""

from llama_index.core.llms import ChatMessage, TextBlock
from llama_index.core.memory import Memory
from llama_index.core.storage.chat_store.base_db import MessageStatus
from mobilerun.utils.redaction import Redactor


async def scrub_chat_history(memory: Memory, redactor: Redactor) -> None:
    if not redactor:
        return
    batches: dict[MessageStatus, list[ChatMessage]] = {}
    changed = False
    for status in (MessageStatus.ARCHIVED, MessageStatus.ACTIVE):
        messages = await memory.aget_all(status=status)
        batches[status] = messages
        for message in messages:
            for block in message.blocks:
                if (
                    isinstance(block, TextBlock)
                    and (safe := redactor.redact(block.text)) != block.text
                ):
                    block.text = safe
                    changed = True
    if changed:
        # Restore both batches in chronological order without replaying archived
        # turns into memory blocks or bringing them back into the active queue.
        await memory.areset()
        for status, messages in batches.items():
            if messages:
                await memory.sql_store.add_messages(memory.session_id, messages, status=status)
