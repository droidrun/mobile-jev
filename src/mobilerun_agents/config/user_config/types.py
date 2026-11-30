from typing import Annotated, Literal

from pydantic import Field

Vision = Literal["off", "on", "only"]
Reasoning = Literal["low", "medium", "high"]
ProviderKind = Literal["llm", "decision"]
PROVIDER_KINDS: dict[str, ProviderKind] = {
    "anthropic": "llm",
    "deepseek": "llm",
    "gemini": "llm",
    "grok": "llm",
    "minimax": "llm",
    "ollama": "llm",
    "openai": "llm",
    "openai_like": "llm",
    "openrouter": "llm",
    "typesafe": "decision",
    "zai": "llm",
}
ScrollDirection = Literal["up", "down", "left", "right"]
Fraction = Annotated[float, Field(ge=0, le=1)]
SwipePath = tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
