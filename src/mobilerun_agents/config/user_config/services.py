from pydantic import Field, SecretStr

from .section import Section


class RecordingConfig(Section):
    enabled: bool = True
    mask_recordings: bool = False


class TracingConfig(Section):
    enabled: bool = False
    provider: str = "phoenix"
    langfuse_secret_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    langfuse_public_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    langfuse_host: str = ""
    langfuse_user_id: str = "anonymous"
    langfuse_session_id: str = ""
