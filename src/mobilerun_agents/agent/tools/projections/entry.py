from __future__ import annotations

import inspect
import json
from collections.abc import Collection, Iterator
from copy import copy
from dataclasses import dataclass
from typing import Any, Literal

from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.extensions import Extension
from mobilerun.core.extensions import Tool as FrameworkTool
from mobilerun.core.mailbox import Mailbox
from mobilerun.core.phone_number import PhoneNumber
from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.prompts import render_prompt

from ..declarations.tool import Tool
from ..models.metadata import ActionMetadata, Source
from ..utils.naming.alias import model_name
from ..utils.schema.arguments import argument_model
from ..utils.schema.privacy import strip_sensitive_constraints
from .registry_tool import RegistryTool

# The model sees a closed subset with stricter options than the Python facade.
_NATIVE_NAMES = (
    "tap",
    "tap_element",
    "swipe",
    "drag",
    "type",
    "key",
    "wait",
    "start_app",
    "stop_app",
    "list_apps",
    "open_deep_link",
)
_NATIVE_FIELDS = {
    "swipe": ("x1", "y1", "x2", "y2", "ms"),
    "type": ("text", "clear"),
    "stop_app": ("app_id",),
    "list_apps": ("include_system_apps",),
    "open_deep_link": ("deep_link",),
}
_NATIVE_DESCRIPTIONS = {
    "tap_element": "Tap an element by its displayed index.",
    "swipe": "Swipe between two screen points.",
    "wait": "Wait for the screen to finish loading or changing.",
    "stop_app": "Stop a running app without clearing its data.",
    "open_deep_link": "Open an HTTP or HTTPS URL on the phone.",
}
_VerificationRole = Literal["mailbox", "phone_number"]
VERIFICATION_READS = frozenset(
    {"wait_for_code", "messages", "emails", "read", "read_message", "list_messages", "inbox"}
)


@dataclass(frozen=True)
class ToolEntry:
    tool: RegistryTool
    arguments: type[BaseModel] | None = None
    local: Tool | None = None
    extension: FrameworkTool | None = None
    verification_role: _VerificationRole | None = None
    credential: bool = False

    def validate(self, arguments: dict[str, Any]) -> BaseModel:
        if self.extension is not None:
            return self.extension.validate_arguments(arguments)
        assert self.arguments is not None
        return self.arguments.model_validate_json(
            json.dumps(arguments, allow_nan=False), strict=True
        )

    @property
    def excluded_names(self) -> frozenset[str]:
        metadata = self.tool.metadata
        canonical = metadata.canonical_name
        return frozenset(
            {
                metadata.get_name(),
                canonical,
                model_name(canonical),
                self.extension.name if self.extension else canonical,
            }
        )

    @property
    def sensitive(self) -> bool:
        return bool(
            self.tool.metadata.sensitive_parameters or self.verification_role or self.credential
        )

    @classmethod
    def native(
        cls, device: AsyncDevice, screen: StepScreen | None, names: Collection[str] | None
    ) -> Iterator[ToolEntry]:
        specs = AsyncDevice.native_actions()
        for name in _NATIVE_NAMES:
            if (names is not None and name not in names) or not device.supports(name):
                continue
            if name == "tap_element" and (
                screen is None or not device.state_provider.tree_supported
            ):
                continue
            spec = specs[name]
            if name == "tap_element":
                arguments = argument_model(name, {"index": (int, ...)})
            elif name == "wait":
                arguments = argument_model(name, {})
            elif name in _NATIVE_FIELDS:
                fields = spec.arguments.model_fields
                arguments = argument_model(
                    name,
                    {
                        "include_system" if parameter == "include_system_apps" else parameter: (
                            fields[parameter].annotation,
                            copy(fields[parameter]),
                        )
                        for parameter in _NATIVE_FIELDS[name]
                    },
                )
            else:
                arguments = spec.arguments
            yield cls(
                RegistryTool(
                    ActionMetadata(
                        name=name,
                        canonical_name=name,
                        description=_NATIVE_DESCRIPTIONS.get(name, spec.description),
                        fn_schema=arguments,
                        input_schema=arguments.model_json_schema(),
                        source=Source.DEVICE,
                        ui_indexed=name == "tap_element",
                    )
                ),
                arguments,
            )

    @classmethod
    def from_local(cls, member: Tool, output: type[BaseModel] | None = None) -> ToolEntry:
        name = member.function.__name__
        arguments = member.arguments
        description = inspect.getdoc(member.function) or name
        schema = arguments.model_json_schema()
        if name == "complete":
            result_schema = output.model_json_schema() if output is not None else None
            description = render_prompt(
                "assets/prompts/complete/description.jinja2", output_schema=result_schema
            )
            # Completion output is validated by the workflow under its distinct retry budget.
            properties = schema["properties"]
            if result_schema is None:
                properties.pop("output", None)
            else:
                properties["output"] = {k: v for k, v in result_schema.items() if k != "$defs"}
                if "$defs" in result_schema:
                    schema["$defs"] = result_schema["$defs"]
        strip_sensitive_constraints(schema, member.sensitive_parameters)
        return cls(
            RegistryTool(
                ActionMetadata(
                    name=model_name(name),
                    canonical_name=name,
                    description=description,
                    fn_schema=None if member.sensitive_parameters else arguments,
                    input_schema=schema,
                    sensitive_parameters=member.sensitive_parameters,
                )
            ),
            arguments,
            local=member,
        )

    @staticmethod
    def verification_kind(owner: Extension) -> _VerificationRole | None:
        match owner:
            case Mailbox():
                return "mailbox"
            case PhoneNumber():
                return "phone_number"
            case _:
                return None

    @classmethod
    def from_extension(cls, member: FrameworkTool, owner: Extension) -> ToolEntry:
        _, _, method = member.canonical_name.partition(".")
        role = cls.verification_kind(owner) if method in VERIFICATION_READS else None
        credential = False
        match owner:
            case CredentialProvider() if method == "type_secret":
                credential = True
        return cls(
            RegistryTool(
                ActionMetadata(
                    name=model_name(member.name),
                    canonical_name=member.canonical_name,
                    description=member.description,
                    fn_schema=None,
                    input_schema=member.input_schema,
                    sensitive_parameters=member.sensitive_parameters,
                    source=f"extension:{owner.name}",
                )
            ),
            extension=member,
            verification_role=role,
            credential=credential,
        )
