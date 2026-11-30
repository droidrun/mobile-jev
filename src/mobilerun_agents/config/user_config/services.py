from pydantic import Field

from .section import Section


class RecordingConfig(Section):
    enabled: bool = True


class TelemetryConfig(Section):
    enabled: bool = True


class TracingConfig(Section):
    enabled: bool = False
    provider: str = "phoenix"
    langfuse_secret_key: str = Field(default="", repr=False)
    langfuse_public_key: str = Field(default="", repr=False)
    langfuse_host: str = ""
    langfuse_user_id: str = "anonymous"
    langfuse_session_id: str = ""
