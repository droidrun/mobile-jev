"""Agent-owned settings, read fresh at call time using exact environment field names."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_FAST_SYSTEM_PROMPT = "assets/prompts/fast_agent/system.jinja2"
DEFAULT_LANGFUSE_BASE_URL = "https://us.cloud.langfuse.com"
DEFAULT_MAX_STEPS = 25
DEFAULT_MODELS = {
    "openai": "gpt-5-mini",
    "anthropic": "claude-sonnet-5",
    "gemini": "gemini-3.8-flash",
    "openrouter": "openai/gpt-5-mini",
}


class _Environment(BaseSettings):
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore",
        env_file=None,
        secrets_dir=None,
        use_attribute_docstrings=True,
    )


class AgentSettings(_Environment):
    MOBILERUN_AGENT_RECORDING_ENABLED: bool | None = None
    """Override the agents.yaml recording preference when set."""

    MOBILERUN_FINALIZE_TELEMETRY_SECONDS: float = 10.0
    """Finalize telemetry seconds."""

    MOBILERUN_OLLAMA_DEFAULT_CONTEXT_WINDOW: int = 32768
    """Ollama default context window."""

    MOBILERUN_MINIMAX_BASE_URL_GLOBAL: str = "https://api.minimax.io/v1"
    """Minimax base url global."""

    MOBILERUN_DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    """Deepseek base url."""

    MOBILERUN_ZAI_BASE_URL: str = "https://api.z.ai/api/paas/v4"
    """Zai base url."""

    MOBILERUN_OLLAMA_BASE_URL: str = "http://localhost:11434"
    """Ollama base url."""

    MOBILERUN_GROK_BASE_URL: str = "https://api.x.ai/v1"
    """Grok base url."""

    PHOENIX_URL: str = "http://0.0.0.0:6006"
    """Phoenix url."""

    PHOENIX_PROJECT_NAME: str = ""
    """Phoenix tracing project name."""

    LANGFUSE_HOST: str | None = None
    """Langfuse host."""

    LANGFUSE_BASE_URL: str | None = None
    """Langfuse base url."""

    @property
    def langfuse_url(self) -> str | None:
        return self.LANGFUSE_BASE_URL or self.LANGFUSE_HOST


class AgentSecrets(_Environment):
    LANGFUSE_PUBLIC_KEY: SecretStr | None = None
    """Langfuse public key."""

    LANGFUSE_SECRET_KEY: SecretStr | None = None
    """Langfuse secret key."""


def get_agent_settings() -> AgentSettings:
    return AgentSettings()


def get_agent_secrets() -> AgentSecrets:
    return AgentSecrets()
