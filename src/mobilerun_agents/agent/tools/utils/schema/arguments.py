from typing import Any

from pydantic import BaseModel, ConfigDict, create_model


def argument_model(name: str, fields: dict[str, Any]) -> type[BaseModel]:
    return create_model(
        name, __config__=ConfigDict(extra="forbid", hide_input_in_errors=True), **fields
    )
