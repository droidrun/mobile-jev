"""Project and dispatch an explicit run-local tool set on one core handle."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field, replace
from inspect import getattr_static, isfunction
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from llama_index.core.tools import BaseTool, ToolSelection
from mobilerun.core.credentials import CredentialProvider
from mobilerun.core.extensions import (
    Extension,
    ToolArgumentsError,
    ToolCallInfo,
    compile_tools,
    get_function_declaration,
    tool_dispatch_guard,
)
from mobilerun.core.mailbox import Mailbox
from mobilerun.core.phone_number import PhoneNumber
from mobilerun.core.runs import ActionRecording
from mobilerun.models.context import JSONValue
from mobilerun.utils.codes import verification_read_codes
from mobilerun.utils.credentials.masking import CredentialMasks
from mobilerun.utils.redaction import Redactor, mask_step_args, secret_scope
from mobilerun_core import AsyncDevice, StaleElement
from pydantic import BaseModel, ValidationError

from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.core.utils.targets.action import ActionTarget
from mobilerun_agents.config.user_config import DecisionConfig, ToolsConfig

from .atomic import AtomicTool, expand_atomic_tools
from .atomic.exceptions import _AtomicInput
from .declarations.completion import complete
from .declarations.tool import RunContext, Tool
from .helpers.coordinates import CoordinateError, check_point, coordinate_pairs
from .helpers.elements import tap_eligible
from .helpers.errors import tool_error_summary
from .models.results import ActionResult, Completion
from .projections.entry import ToolEntry, VerificationRead, VerificationRole
from .utils.naming.alias import model_name
from .utils.privacy.values import sensitive_values

_VERIFICATION_CONTRACTS: tuple[tuple[VerificationRole, type[Mailbox] | type[PhoneNumber]], ...] = (
    ("mailbox", Mailbox),
    ("phone_number", PhoneNumber),
)
_VERIFICATION_READS = frozenset(
    {"wait_for_code", "messages", "emails", "read", "read_message", "list_messages", "inbox"}
)
_MISSING = object()


@dataclass
class _RunPrivacy:
    feedback: list[str] = field(default_factory=list, repr=False)
    sensitive_seen: bool = False


@dataclass(frozen=True)
class ToolRegistry:
    """Model projections and dispatch on the current run's device and screen."""

    device: AsyncDevice = field(repr=False, compare=False)
    config: ToolsConfig
    decision_config: DecisionConfig
    screen: StepScreen | None = field(repr=False, compare=False)
    recorder: ActionRecording | None = field(repr=False, compare=False)
    redactor: Redactor = field(repr=False, compare=False)
    _members: tuple[ToolEntry, ...] = field(repr=False)
    _verification_names: frozenset[str] = field(repr=False)
    _outbound_names: frozenset[str] = field(repr=False)
    by_name: Mapping[str, BaseTool] = field(init=False, repr=False)
    _entries: Mapping[str, ToolEntry] = field(init=False, repr=False)
    _privacy: _RunPrivacy = field(default_factory=_RunPrivacy, repr=False, compare=False)

    @classmethod
    def from_tools(
        cls,
        device: AsyncDevice,
        tools: Sequence[Tool],
        tool_config: ToolsConfig,
        output_model: type[BaseModel] | None = None,
        decision_config: DecisionConfig | None = None,
        *,
        extensions: Sequence[Extension] = (),
        screen: StepScreen | None = None,
        recorder: ActionRecording | None = None,
        redactor: Redactor | None = None,
        native_names: Collection[str] | None = None,
    ) -> ToolRegistry:
        """Compile and dispatch tools from the same checked extension instances."""
        if recorder is not None:
            if recorder.device is not device or (
                redactor is not None and recorder.redactor is not redactor
            ):
                raise ValueError("Registry and recorder must share the device and redactor")
            redactor = recorder.redactor
        extensions = tuple(extensions)
        owners = {extension.name: extension for extension in extensions}
        if len(owners) != len(extensions):
            raise ValueError("Duplicate registry extension namespace")
        reads: dict[str, VerificationRead] = {}
        outbound_names: set[str] = set()
        for owner in owners.values():
            if isinstance(owner, CredentialProvider):
                target = owner.device
                if target is not None and target is not device:
                    raise ValueError("Credential provider is bound to a different device")
            owner_type = type(owner)
            for role, contract in _VERIFICATION_CONTRACTS:
                # The compiler binds class methods even when the instance shadows them.
                if not all(
                    (
                        isfunction(method := getattr_static(owner_type, name, None))
                        or (
                            isinstance(method, (staticmethod, classmethod))
                            and callable(method.__func__)
                        )
                        if isfunction(getattr_static(contract, name, None))
                        else getattr_static(owner, name, _MISSING) is not _MISSING
                    )
                    for name in contract.__abstractmethods__
                ):
                    continue
                # Protect canonical public names and declarations of protected Python methods.
                outbound_names.add(f"{owner.name}.send")
                reads.update(
                    (f"{owner.name}.{method}", VerificationRead(role, method))
                    for method in _VERIFICATION_READS
                )
                for method in _VERIFICATION_READS | {"send"}:
                    operation = getattr_static(owner_type, method, None)
                    if not isfunction(operation):
                        continue
                    declaration = get_function_declaration(operation)
                    if declaration is None:
                        continue
                    canonical = f"{owner.name}.{declaration.name}"
                    if method == "send":
                        outbound_names.add(canonical)
                    else:
                        reads[canonical] = VerificationRead(role, method)
                break
        entries = list(ToolEntry.native(device, screen, native_names))
        for member in compile_tools(extensions):
            canonical = member.canonical_name
            if canonical in outbound_names:
                continue  # Outbound messages require explicit host billing policy.
            entries.append(
                ToolEntry.from_extension(
                    member, owners[canonical.partition(".")[0]], reads.get(canonical)
                )
            )
        entries.extend(ToolEntry.from_local(member, output_model) for member in tools)
        if not any(member.function.__name__ == "complete" for member in tools):
            entries.append(ToolEntry.from_local(complete, output_model))
        return cls(
            device,
            tool_config,
            decision_config or DecisionConfig(),
            screen,
            recorder,
            redactor if redactor is not None else Redactor(),
            tuple(entries),
            frozenset(reads),
            frozenset(outbound_names),
        )

    def __post_init__(self) -> None:
        names: dict[str, ToolEntry] = {}
        parents: dict[str, str] = {}
        disabled = frozenset(self.config.exclude or ())
        for entry in self._members:
            metadata = entry.tool.metadata
            name, canonical = metadata.get_name(), metadata.canonical_name
            for alias in (name, model_name(canonical)):
                if alias in parents and parents[alias] != canonical:
                    raise ValueError(f"Duplicate tool name: {alias}")
                parents[alias] = canonical
            if name in names:
                raise ValueError(f"Duplicate tool name: {name}")
            names[name] = entry
        offered = {
            name: entry
            for name, entry in names.items()
            if name in {"complete", "wait"} or not (disabled & entry.excluded_names)
        }
        object.__setattr__(self, "_entries", MappingProxyType(offered))
        object.__setattr__(
            self, "by_name", MappingProxyType({name: entry.tool for name, entry in offered.items()})
        )

    def with_tools(self, tools: Sequence[Tool]) -> ToolRegistry:
        """Expose additional tools without resetting run privacy."""
        return (
            replace(self, _members=(*self._members, *map(ToolEntry.from_local, tools)))
            if tools
            else self
        )

    @property
    def has_sensitive(self) -> bool:
        return any(entry.sensitive for entry in self._entries.values())

    @property
    def requires_typed_completion(self) -> bool:
        complete = self.by_name.get("complete")
        return complete is not None and "output" in complete.metadata.get_parameters_dict().get(
            "properties", {}
        )

    @property
    def sensitive_seen(self) -> bool:
        return self._privacy.sensitive_seen or self.redactor.sensitive_ui

    def is_sensitive_choice(self, name: str) -> bool:
        return (entry := self._entries.get(name)) is not None and entry.sensitive

    def tools(
        self, exclude: Collection[str] = (), include: Sequence[BaseTool] = ()
    ) -> tuple[BaseTool, ...]:
        disabled = frozenset(exclude)
        for member in include:
            if member.metadata.get_name() in self.by_name:
                raise ValueError(f"Duplicate tool name: {member.metadata.get_name()}")
        return tuple(
            entry.tool for entry in self._entries.values() if not (entry.excluded_names & disabled)
        ) + tuple(member for member in include if member.metadata.get_name() not in disabled)

    async def atomic_tools(
        self,
        exclude: Collection[str] = (),
        snapshot: StepSnapshot | None = None,
        goal: str = "",
        include: Sequence[BaseTool] = (),
    ) -> tuple[AtomicTool, ...]:
        return await expand_atomic_tools(
            self.tools(exclude, include),
            _AtomicInput(
                self.device,
                snapshot.ui if snapshot is not None else None,
                goal,
                self.config,
                self.decision_config,
            ),
        )

    def validate(self, call: ToolSelection) -> str | None:
        """Check arguments without dispatching a tool or writing evidence."""
        name = call.tool_name
        entry = self._entries.get(name)
        if entry is None:
            return "Unavailable tool"
        if (
            call.tool_kwargs.keys()
            - entry.tool.metadata.get_parameters_dict().get("properties", {}).keys()
            and name != "complete"
        ):
            return f"Unexpected arguments for {name}."
        try:
            entry.validate(call.tool_kwargs)
        except (ValidationError, ValueError, TypeError, ToolArgumentsError) as error:
            if entry.tool.metadata.sensitive_parameters:
                return f"Invalid arguments for {name}."
            detail = tool_error_summary(error, entry.arguments)
            return self.redactor.redact(f"Invalid arguments for {name}: {detail}")
        return None

    def resolve(self, call: ToolSelection) -> ToolSelection:
        """Keep the call ID and resolve its model-facing alias for the action trace."""
        entry = self._entries.get(call.tool_name)
        if entry is None:
            return call
        name = entry.tool.metadata.canonical_name
        change: dict[str, Any] = {"tool_name": name}
        if name == "wait":
            change["tool_kwargs"] = {"seconds": self.config.wait_duration}
        return call.model_copy(update=change)

    def _secrets(self, call: ToolSelection, entry: ToolEntry | None) -> tuple[str, ...]:
        return (
            tuple(
                value
                for key in entry.tool.metadata.sensitive_parameters
                if key in call.tool_kwargs
                for value in sensitive_values(call.tool_kwargs[key])
            )
            if entry is not None
            else ()
        )

    def _safe_arguments(self, call: ToolSelection, entry: ToolEntry | None) -> dict[str, JSONValue]:
        sensitive = entry.tool.metadata.sensitive_parameters if entry is not None else ()
        return mask_step_args(
            {key: "***" if key in sensitive else value for key, value in call.tool_kwargs.items()}
        )

    def redact_selection(
        self, calls: list[ToolSelection], thought: str | None
    ) -> tuple[list[ToolSelection], str | None]:
        """Redact trace and event copies without modifying dispatched inputs."""
        secrets = tuple(
            secret
            for call in calls
            for secret in self._secrets(call, self._entries.get(call.tool_name))
        )
        with secret_scope(*secrets, redactor=self.redactor) as masks:
            safe_calls = [
                call.model_copy(
                    update={
                        "tool_id": masks.redact(call.tool_id),
                        "tool_name": masks.redact(call.tool_name),
                        "tool_kwargs": self._safe_arguments(
                            call, self._entries.get(call.tool_name)
                        ),
                    }
                )
                for call in calls
            ]
            return safe_calls, masks.redact(thought) if thought is not None else None

    def take_verification_feedback(self) -> list[str]:
        """Drain raw codes for the next selector only, never workflow state."""
        feedback = self._privacy.feedback[:]
        self._privacy.feedback.clear()
        return feedback

    async def execute(self, call: ToolSelection, ctx: RunContext) -> object:
        entry = self._entries.get(call.tool_name)
        if entry is None:
            raise ValueError("Unavailable tool")
        self.redactor.remember_sensitive(self._secrets(call, entry))
        uses_secret = any(self.redactor.redact(s) != s for s in sensitive_values(call.tool_kwargs))
        if entry.sensitive or uses_secret:
            self._privacy.sensitive_seen = True
        if entry.credential or (call.tool_name == "type" and uses_secret):
            self.redactor.mark_sensitive()

        def guard(info: ToolCallInfo) -> None:
            name = info.canonical_name
            if name in self._outbound_names:
                raise ValueError("Sending messages requires host authorization")
            if name in self._verification_names and (
                entry.verification_read is None or name != entry.tool.metadata.canonical_name
            ):
                raise ValueError("Verification reads must be selected directly")

        with (
            secret_scope(redactor=self.redactor),
            tool_dispatch_guard(guard),
            CredentialMasks.scope(redactor=self.redactor),
        ):
            if entry.extension is not None:
                return await self._invoke_extension(entry, call)
            try:
                parsed = entry.validate(call.tool_kwargs)
            except (TypeError, ValueError):
                if not entry.tool.metadata.sensitive_parameters:
                    raise
                raise ToolArgumentsError("Invalid arguments for sensitive tool") from None
            if entry.local is not None:
                return self._safe_result(await entry.local.invoke(ctx, self.device, parsed))
            return await self._invoke_native(entry.tool.metadata.canonical_name, ctx, dict(parsed))

    async def _invoke_extension(self, entry: ToolEntry, call: ToolSelection) -> ActionResult:
        member = entry.extension
        assert member is not None

        try:
            async with AsyncExitStack() as stack:
                receipt = None
                if self.recorder is not None:
                    member.validate_arguments(call.tool_kwargs)
                    name = member.canonical_name
                    if member.is_atomic:
                        bound = member.bound_arguments
                        if bound is None:
                            name = member.name
                            arguments: dict[str, JSONValue] = {"opaque": "***"}
                        else:
                            arguments = mask_step_args(dict(bound))
                    else:
                        # Keep validated input keys, not serialization aliases or defaults.
                        arguments = self._safe_arguments(call, entry)
                    receipt = await stack.enter_async_context(
                        self.recorder.extension_call(name, arguments)
                    )
                result = await member.invoke(call.tool_kwargs)
                codes = (
                    tuple(dict.fromkeys(verification_read_codes(*entry.verification_read, result)))
                    if entry.verification_read is not None
                    else ()
                )
                self.redactor.remember_codes(*codes)
                if receipt is not None:
                    receipt.set_result(False if result is False else None)
            if codes:
                self._privacy.feedback.append("Verification codes: " + ", ".join(codes))
            if entry.verification_read is not None:
                return ActionResult(
                    result is not False,
                    (
                        "Verification details supplied to the next selector."
                        if codes
                        else "No verification code returned."
                    ),
                )
            if entry.sensitive:
                return ActionResult(result is not False, call.tool_name)
            return self._summary(call.tool_name, result)
        except Exception as error:
            return ActionResult(False, self.redactor.redact(tool_error_summary(error)))

    def _safe_result(self, result: object) -> object:
        match result:
            case Completion(success=success, message=message, output=output):
                return Completion(
                    success,
                    self.redactor.redact(message) if message is not None else None,
                    output,  # The workflow validates the original shape before masking it.
                )
            case ActionResult(summary=summary):
                return replace(result, summary=self.redactor.redact(summary))
            case str():
                return self.redactor.redact(result)
            case None | bool():
                return result
            case _:
                return self.redactor.redact(str(result))

    def _summary(self, title: str, result: object) -> ActionResult:
        suffix = "" if result is None or result is True else f" → {result!r}"
        return ActionResult(result is not False, self.redactor.redact(title + suffix))

    async def _invoke_native(
        self, name: str, ctx: RunContext, args: dict[str, Any]
    ) -> ActionResult:
        try:
            if not self.device.supports(name):
                return ActionResult(False, "Operation unavailable on the current device")
            if name == "wait":
                await self.device.wait(self.config.wait_duration)
                return ActionResult(True, name)
            if name == "list_apps":
                apps = await self.device.list_apps(include_system_apps=args["include_system"])
                return self._summary(name, [asdict(app) for app in apps])
            title = name
            coordinates = coordinate_pairs(args)
            if coordinates or name == "tap_element":
                snapshot = (await ctx.store.get_state()).current
                if snapshot is None:
                    return ActionResult(False, "Current screen unavailable")
                for x, y in coordinates:
                    check_point(args[x], args[y], snapshot.ui.geometry)
                if target := ActionTarget.resolve(name, args, snapshot.ui):
                    label = target.label()
                    title = (
                        f"tapped [{target.index}] {label}"
                        if target.index is not None
                        else f"{name} {label}"
                    )
                if name == "tap_element":
                    assert self.screen is not None
                    live = self.screen.current(snapshot)
                    row = snapshot.ui.element(args["index"])
                    if live is None or row is None:
                        raise StaleElement("The displayed element is no longer available")
                    if not tap_eligible(row, snapshot.ui.geometry.input_size):
                        return ActionResult(False, "The displayed element is not a tap target")
                    await self.device.tap_element(live.element(args["index"]))
                    return self._summary(title, None)
            if name == "open_deep_link":
                url = urlsplit(args["deep_link"])
                if (
                    url.scheme not in {"http", "https"}
                    or not url.hostname
                    or url.username is not None
                    or url.password is not None
                ):
                    return ActionResult(
                        False, "Expected an HTTP(S) URL without embedded credentials"
                    )
            if name == "swipe" and args["ms"] is not None and self.device.info().backend == "cloud":
                duration = args["ms"]
                if not duration.is_integer() or duration < 10:
                    return ActionResult(
                        False,
                        "Cloud swipe duration must be a whole number of milliseconds (minimum 10)",
                    )
                args["ms"] = int(duration)
            # Only the fixed allow-list can reach this branch.
            result = await getattr(self.device, name)(**args)
            return self._summary(title, result)
        except CoordinateError as error:
            return ActionResult(False, self.redactor.redact(str(error)))
        except Exception as error:
            return ActionResult(False, self.redactor.redact(tool_error_summary(error)))
