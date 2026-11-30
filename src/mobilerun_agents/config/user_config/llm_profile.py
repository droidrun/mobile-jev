from pydantic import Field, HttpUrl, field_validator
from pydantic_core import PydanticCustomError

from .profile import BaseProfile
from .types import Reasoning, Vision

_BASE_URL_MESSAGE = (
    "Profile base URL must not contain userinfo, a query string, or a fragment; "
    "use `mobilerun agent providers add` for credentials."
)


class LLMProfile(BaseProfile):
    _expected_kind = "llm"
    model: str = Field(min_length=1)
    reasoning: Reasoning | None = None
    vision: Vision | None = None
    temperature: float | None = None
    base_url: str | None = None

    @field_validator("base_url")
    @classmethod
    def _base_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        url = HttpUrl(value)
        # HttpUrl strips an empty userinfo marker (`https://@host`). Check the
        # original authority as well as the parsed URL.
        authority = value.partition(":")[2].replace("\\", "/").lstrip("/").partition("/")[0]
        if (
            "@" in authority
            or url.username is not None
            or url.password is not None
            or url.query is not None
            or url.fragment is not None
        ):
            raise PydanticCustomError("profile_credentials", _BASE_URL_MESSAGE)
        return str(url)
