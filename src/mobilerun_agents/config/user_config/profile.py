import re
from typing import ClassVar

from pydantic import Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from .section import Section
from .types import PROVIDER_KINDS, ProviderKind

CREDENTIAL_MESSAGE = "Profiles cannot contain credentials; use `mobilerun agent providers add`."


def _credential_name(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    return normalized in {
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "credentials",
        "headers",
        "kwargs",
        "pass",
        "pwd",
        "sig",
    } or normalized.endswith(
        ("key", "token", "password", "passwd", "secret", "credential", "signature")
    )


class BaseProfile(Section):
    provider: str = Field(min_length=1)
    _expected_kind: ClassVar[ProviderKind]

    @property
    def kind(self) -> ProviderKind:
        return self._expected_kind

    @field_validator("provider")
    @classmethod
    def _provider_kind(cls, provider: str) -> str:
        if (kind := PROVIDER_KINDS.get(provider)) is None:
            raise PydanticCustomError(
                "profile_provider", "Unknown provider; see `mobilerun agent profiles add --help`."
            )
        if kind != cls._expected_kind:
            raise ValueError(f"Provider does not support {cls._expected_kind} profile settings")
        return provider

    @model_validator(mode="before")
    @classmethod
    def _reject_credential_fields(cls, value: object) -> object:
        if type(value) is dict and any(_credential_name(str(key)) for key in value):
            raise PydanticCustomError("profile_credentials", CREDENTIAL_MESSAGE)
        return value
