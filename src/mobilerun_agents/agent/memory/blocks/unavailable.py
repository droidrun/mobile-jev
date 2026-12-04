from llama_index.core.memory import StaticMemoryBlock


class UnavailableBlock(StaticMemoryBlock):
    """A built-in that must be omitted on a given platform."""
