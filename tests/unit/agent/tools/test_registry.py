import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, tzinfo
from typing import Annotated, Literal, Optional, Union
from uuid import UUID

import pytest
from llama_index.core.tools import ToolSelection
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.extensions import (
    Extension,
    bind_atomic,
    compile_tools,
    function,
    tool_dispatch_guard,
)
from mobilerun.core.phone_number import PhoneNumber
from mobilerun.core.runs import ActionRecording
from mobilerun.core.screen import ScreenProvider
from mobilerun.macro import MacroPlayer, build_macro, load_macro
from mobilerun.models import SmsMessage
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)
from pydantic_core import PydanticCustomError, SchemaValidator, core_schema

from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.tools.helpers.errors import tool_error_summary
from mobilerun_agents.agent.tools.models.results import ActionResult, Completion
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, execute_tool, fake_device


def call(name, **arguments):
    return ToolSelection(tool_id="x", tool_name=name, tool_kwargs=arguments)


class Bench(Extension):
    default_name = "bench"

    @function
    async def ping(self, text: str) -> str:
        """Return the supplied bench label."""
        return text


class Inbox(Extension):
    default_name = "email"

    @property
    def address(self) -> str | None:
        raise AssertionError("Tool discovery must not resolve the mailbox address")

    @function
    async def wait_for_code(
        self, *, sender: str | None = None, timeout: float = 60, after: datetime | None = None
    ) -> str:
        """Read one synthetic result."""
        return "482913"


def registry(phone, *extensions, native_names=(), **options):
    return ToolRegistry.from_tools(
        phone,
        (),
        ToolsConfig(),
        native_names=native_names,
        extensions=extensions,
        **options,
    )


def test_native_swipe_uses_core_duration_constraint_without_exposing_hold():
    phone = fake_device(driver=FakeDriver(supported={"swipe"}))
    tools = registry(phone, native_names={"swipe"})
    args = {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
    assert tools.validate(call("swipe", **args, ms=10)) is None
    assert tools.validate(call("swipe", **args, ms=-1)) is not None
    assert tools.validate(call("swipe", **args, hold_ms=10)) is not None


def test_native_allowlist_is_gated_by_capabilities_and_never_widened():
    phone = fake_device(driver=FakeDriver(supported={"tap", "uninstall_app"}))
    tools = registry(phone, native_names={"tap", "uninstall_app", "type"})
    assert set(tools.by_name) == {"tap", "complete"}
    assert tools.device is phone


@pytest.mark.anyio
async def test_list_apps_is_offered_only_on_supported_devices():
    unsupported = fake_device(driver=FakeDriver(supported={"tap"}))
    assert "list_apps" not in registry(unsupported, native_names={"list_apps"}).by_name
    driver = FakeDriver(apps=[{"packageName": "example.notes", "label": "Notes"}])
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, native_names={"list_apps"})
        assert "list_apps" in tools.by_name
        turn = Turn(device=phone, registry=tools)
        ordinary = await execute_tool(turn, "list_apps")
        all_apps = await execute_tool(turn, "list_apps", include_system=True)
        assert ordinary.success and "example.notes" in ordinary.summary
        assert "Notes" in ordinary.summary
        assert all_apps.success and "example.notes" in all_apps.summary
    assert driver.calls == [
        ("get_apps", (), {"include_system": False}),
        ("get_apps", (), {"include_system": True}),
    ]


@pytest.mark.anyio
async def test_native_uses_core_dispatch_once_and_safe_failure(tmp_path):
    driver = FakeDriver(failures={"start_app": RuntimeError("do not echo fixture detail")})
    async with (
        fake_device(driver=driver) as phone,
        ActionRecording(phone, runs_dir=tmp_path) as rec,
    ):
        tools = registry(phone, native_names={"type", "start_app"}, recorder=rec)
        turn = Turn(device=phone, registry=tools)
        assert (await execute_tool(turn, "type", text="ordinary text")).success
        assert await execute_tool(turn, "start_app", app_id="sample") == ActionResult(
            False, "RuntimeError"
        )
    rows = [json.loads(row) for row in (rec.run_dir / "steps.jsonl").read_text().splitlines()]
    assert [row["action"] for row in rows] == ["type", "start_app"]
    assert [row["ok"] for row in rows] == [True, False]
    assert [entry[0] for entry in driver.calls] == ["input_text", "start_app"]


@pytest.mark.anyio
async def test_projected_index_must_still_match_native_observation():
    driver = FakeDriver()
    async with fake_device(
        driver=driver, hitl_gate=lambda action, _: action == "device.tap_element"
    ) as phone:
        observed = await phone.observe()
        phone.state_provider = ScriptedStateProvider(observed, replace(observed, elements=()))
        screen = StepScreen(ScreenProvider(phone))
        snapshot = await screen.observe()
        tools = registry(phone, native_names={"tap", "tap_element"}, screen=screen)
        turn = Turn(device=phone, registry=tools, snapshot=snapshot)
        [displayed] = snapshot.ui.elements
        result = await execute_tool(turn, "tap_element", index=displayed.index)
        assert result == ActionResult(False, "StaleElement: observe the screen and select again")
        assert [entry[0] for entry in driver.calls] == ["get_ui_tree"]


@pytest.mark.anyio
async def test_index_projection_cannot_dispatch_on_another_core_handle():
    left = FakeDriver(device_id="left")
    right = FakeDriver(device_id="right")

    def approve(action, _):
        return action == "device.tap_element"

    async with (
        fake_device(driver=left, hitl_gate=approve) as phone,
        fake_device(driver=right, hitl_gate=approve) as other,
    ):
        screen = StepScreen(ScreenProvider(other))
        snapshot = await screen.observe()
        tools = registry(phone, native_names={"tap_element"}, screen=screen)
        turn = Turn(device=phone, registry=tools, snapshot=snapshot)
        [displayed] = snapshot.ui.elements
        result = await execute_tool(turn, "tap_element", index=displayed.index)
        assert not result.success
        assert "tap" not in [row[0] for row in left.calls + right.calls]


@pytest.mark.anyio
async def test_coordinate_dispatch_uses_pinned_native_pixels():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        screen = StepScreen(ScreenProvider(phone))
        snapshot = await screen.observe()
        tools = registry(phone, native_names={"tap"}, screen=screen)
        turn = Turn(device=phone, registry=tools, snapshot=snapshot)
        assert (await execute_tool(turn, "tap", x=10, y=12)).success
        assert not (await execute_tool(turn, "tap", x=100, y=12)).success
        assert [entry for entry in driver.calls if entry[0] == "tap"] == [("tap", (10, 12), {})]


@pytest.mark.anyio
async def test_extension_alias_dispatch_and_canonical_exclusion():
    service = Bench()
    async with fake_device() as phone:
        tools = registry(phone, service)
        chosen = call("bench__ping", text="ready")
        assert tools.resolve(chosen) == call("bench.ping", text="ready")
        assert (
            "text" in json.loads(tools.by_name["bench__ping"].metadata.fn_schema_str)["properties"]
        )
        assert {entry.metadata.get_name() for entry in tools.tools(exclude={"bench.ping"})} == {
            "complete"
        }
        assert tools.validate(call("bench__ping", text="ready", extra=True)) is not None
        assert tools.validate(call("bench__ping", text=42)) is not None
        assert tools.validate(chosen) is None
        turn = Turn(device=phone, registry=tools)
        assert "ready" in (await execute_tool(turn, "bench__ping", text="ready")).summary


def test_excluded_alias_cannot_hide_a_collision():
    @tool
    async def bench__ping() -> None:
        """Duplicate an existing model-facing alias."""

    service = Bench()
    with pytest.raises(ValueError, match="Duplicate tool name"):
        ToolRegistry.from_tools(
            fake_device(),
            (bench__ping,),
            ToolsConfig(exclude=["bench.ping"]),
            extensions=(service,),
        )


@pytest.mark.anyio
async def test_vault_binding_checks_device_handle_not_id():
    left = FakeDriver(device_id="shared-id")
    right = FakeDriver(device_id="shared-id")
    data = {"work": "fixture-credential-value"}
    async with fake_device(driver=left) as phone, fake_device(driver=right) as other:
        assert phone is not other and phone.device_id == other.device_id
        with pytest.raises(ValueError, match="different device") as error:
            registry(phone, DictCredentials(data, device=other))
        assert "shared-id" not in str(error.value)
        assert left.calls == right.calls == []

        tools = registry(phone, DictCredentials(data, device=phone))
        assert (
            await execute_tool(Turn(device=phone, registry=tools), "vault__type_secret_work")
        ).success
        assert [name for name, *_ in left.calls].count("input_text") == 1
        assert right.calls == []


@pytest.mark.anyio
async def test_stale_vault_catalog_cannot_dispatch_on_either_device():
    left = FakeDriver(device_id="shared-id")
    right = FakeDriver(device_id="shared-id")
    data = {"work": "fixture-credential-value"}
    async with fake_device(driver=left) as phone, fake_device(driver=right) as other:
        assert phone is not other and phone.device_id == other.device_id
        vault = DictCredentials(data, device=phone)
        stale = compile_tools((DictCredentials(data, device=other),))
        # Exercise the obsolete call shape: callers must not be able to inject a catalog.
        try:
            tools = ToolRegistry.from_tools(
                phone, (), ToolsConfig(), extensions=(vault,), extension_tools=stale
            )
        except TypeError as error:
            assert "extension_tools" in str(error)
        else:
            await execute_tool(Turn(device=phone, registry=tools), "vault__type_secret_work")
            # Report verbs only so synthetic credential values never enter test output.
            assert [name for name, *_ in left.calls + right.calls] == []
            pytest.fail("Registry accepted a stale compiled vault catalog")
        assert left.calls == right.calls == []


@pytest.mark.anyio
async def test_unbound_vault_still_offers_metadata_but_cannot_type():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, DictCredentials({"work": "fixture-credential-value"}))
        turn = Turn(device=phone, registry=tools)
        metadata = await execute_tool(turn, "vault__list")
        assert metadata.success and "work" in metadata.summary
        assert not (await execute_tool(turn, "vault__type_secret_work")).success
        assert driver.calls == []


@pytest.mark.anyio
async def test_credential_atomic_groups_core_call_and_masks_later_rows(tmp_path):
    marker = "fixture-credential-value"
    driver = FakeDriver()
    async with (
        fake_device(driver=driver) as phone,
        ActionRecording(phone, runs_dir=tmp_path) as rec,
    ):
        vault = DictCredentials({"work": marker}, device=phone)
        tools = registry(phone, vault, native_names={"type"}, recorder=rec)
        turn = Turn(device=phone, registry=tools)
        assert tools.is_sensitive_choice("vault__type_secret_work")
        assert (await execute_tool(turn, "vault__type_secret_work")).success
        assert (await execute_tool(turn, "type", text=marker)).success
    text = (rec.run_dir / "steps.jsonl").read_text()
    assert marker not in text
    first, second = map(json.loads, text.splitlines())
    assert first["action"] == "extension_call" and first["ok"]
    assert second["action"] == "type" and second["args"]["text"] == "***"
    assert [entry[0] for entry in driver.calls].count("input_text") == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "state,expected_args",
    [
        ("simple", {"name": "work"}),
        ("packaged", {"name": "work", "package": "example.app"}),
        ("unscoped", {"name": "work", "unscoped": True}),
    ],
)
async def test_recorded_credential_alias_builds_and_replays_against_same_vault(
    tmp_path, monkeypatch, state, expected_args
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    marker = "fixture-credential-value"
    typed = []

    class CredentialDriver(FakeDriver):
        async def input_text(self, text: str, **kwargs) -> bool:
            typed.append(text == marker)
            return await super().input_text(text, **kwargs)

    async with fake_device(driver=CredentialDriver()) as phone:
        data = (
            {"work": marker}
            if state == "simple"
            else {
                None: {"work": {"password": marker if state == "unscoped" else "unused"}},
                "example.app": {"work": {"password": marker if state == "packaged" else "unused"}},
            }
        )
        names = {
            "simple": "vault__type_secret_work",
            "packaged": "vault__type_secret__encoded_p6578616d706c652e617070_n776f726b",
            "unscoped": "vault__type_secret__encoded_u_n776f726b",
        }
        vault = DictCredentials(data, device=phone)
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            tools = registry(phone, vault, recorder=rec)
            turn = Turn(device=phone, registry=tools)
            assert (await execute_tool(turn, names[state])).success
        steps_path = rec.run_dir / "steps.jsonl"
        assert marker not in steps_path.read_text()
        macro_path = build_macro(steps_path, "vault-input")
        steps = load_macro(macro_path)
        assert await MacroPlayer(phone, extensions=(vault,)).replay_macro(steps)
        assert [step.action.arguments for step in steps] == [
            {"name": "vault.type_secret", "arguments": expected_args}
        ]
        assert marker not in macro_path.read_text()
    assert typed == [True, True]


@pytest.mark.anyio
async def test_recorded_extension_input_alias_replays_and_sensitive_args_stay_masked(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    marker = "fixture-sensitive-value"
    seen = []

    class Service(Extension):
        default_name = "bench"

        @function
        async def ping(
            self,
            text: Annotated[str, Field(alias="wireText", serialization_alias="outText")],
        ) -> None:
            """Accept a wire alias that differs from the serialization alias."""
            seen.append(text)

        @function(sensitive_parameters=("token",))
        async def audit(self, text: Annotated[str, Field(alias="wireText")], token: str) -> bool:
            """Accept an aliased label and a sensitive value."""
            return text == "audit" and token == marker

    service = Service()
    async with fake_device() as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            tools = registry(phone, service, recorder=rec)
            turn = Turn(device=phone, registry=tools)
            assert (await execute_tool(turn, "bench__ping", wireText="ready")).success
            assert (
                await execute_tool(turn, "bench__audit", wireText="audit", token=marker)
            ).success
        steps_path = rec.run_dir / "steps.jsonl"
        evidence = steps_path.read_text()
        assert marker not in evidence
        replayable, audit = map(json.loads, evidence.splitlines())
        macro_path = build_macro(steps_path, "wire-alias")
        steps = load_macro(macro_path)
        assert await MacroPlayer(phone, extensions=(service,)).replay_macro(steps)
    assert [step.action.arguments for step in steps] == [replayable["args"]]
    assert replayable["args"] == {"name": "bench.ping", "arguments": {"wireText": "ready"}}
    assert audit["args"] == {
        "name": "bench.audit",
        "arguments": {"wireText": "audit", "token": "***"},
    }
    assert seen == ["ready", "ready"]


@pytest.mark.anyio
async def test_recorded_atomic_input_alias_builds_and_replays(tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    seen = []

    def choices(bound):
        async def ready() -> None:
            await bound("ok")

        return (bind_atomic(ready, {"wireText": "ok"}),)

    class Service(Extension):
        default_name = "bench"

        @function(to_atomic=choices)
        async def ping(
            self,
            text: Annotated[str, Field(validation_alias="wireText", serialization_alias="outText")],
        ) -> None:
            seen.append(text)

    service = Service()
    async with fake_device() as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            tools = registry(phone, service, recorder=rec)
            assert (await execute_tool(Turn(device=phone, registry=tools), "bench__ready")).success
        steps_path = rec.run_dir / "steps.jsonl"
        row = json.loads(steps_path.read_text())
        steps = load_macro(build_macro(steps_path, "atomic-wire-alias"))
        assert await MacroPlayer(phone, extensions=(service,)).replay_macro(steps)
    assert row["action"] == "extension_call" and row["ok"]
    assert row["args"] == {"name": "bench.ping", "arguments": {"wireText": "ok"}}
    assert [step.action.arguments for step in steps] == [row["args"]]
    assert seen == ["ok", "ok"]


@pytest.mark.anyio
async def test_opaque_and_sensitive_atomics_are_audited_but_not_published(tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    marker = "fixture-bound-sensitive-value"

    def opaque(bound):
        async def fixed() -> None:
            await bound()

        return (fixed,)

    def sensitive(bound):
        async def bound_value() -> bool:
            return await bound(marker)

        return (bind_atomic(bound_value, {"token": marker}),)

    class Service(Bench):
        @function(to_atomic=opaque)
        async def fixed(self) -> None:
            """Perform an opaque action with the same name as its alias."""

        @function(to_atomic=sensitive, sensitive_parameters=("token",))
        async def read(self, token: str) -> bool:
            return token == marker

    async with fake_device() as phone, ActionRecording(phone, runs_dir=tmp_path) as rec:
        tools = registry(phone, Service(), recorder=rec)
        turn = Turn(device=phone, registry=tools)
        assert (await execute_tool(turn, "bench__fixed")).success
        assert (await execute_tool(turn, "bench__bound_value")).success
        assert (await execute_tool(turn, "bench__ping", text="ready")).success
    steps_path = rec.run_dir / "steps.jsonl"
    assert marker not in steps_path.read_text()
    opaque_row, sensitive_row, _ = map(json.loads, steps_path.read_text().splitlines())
    assert opaque_row["ok"] and opaque_row["args"]["name"] == "bench.fixed"
    assert sensitive_row["ok"] and sensitive_row["args"] == {
        "name": "bench.read",
        "arguments": {"token": "***"},
    }
    steps = load_macro(build_macro(steps_path, "safe-actions"))
    assert [step.action.arguments["name"] for step in steps] == ["bench.ping"]


@pytest.mark.anyio
@pytest.mark.parametrize("declaration", ["default", "renamed", "shadowed"])
async def test_verification_code_is_delivered_only_once_and_masks_generic_results(
    tmp_path, monkeypatch, declaration
):
    class RenamedInbox(Inbox):
        @function(name="fetch_pin")
        async def wait_for_code(self) -> str:
            """Return a synthetic code."""
            return "482913"

    async with fake_device() as phone, ActionRecording(phone, runs_dir=tmp_path) as rec:
        renamed = declaration != "default"
        inbox = (RenamedInbox if renamed else Inbox)(name="recovery")
        if declaration == "shadowed":
            monkeypatch.setattr(inbox, "wait_for_code", None)
        tools = registry(phone, inbox, Bench(), recorder=rec)
        turn = Turn(device=phone, registry=tools)
        name = "recovery__fetch_pin" if renamed else "recovery__wait_for_code"
        read = await execute_tool(turn, name)
        assert read.success and "482913" not in read.summary
        [feedback] = tools.take_verification_feedback()
        assert "482913" in feedback
        assert tools.take_verification_feedback() == []
        echo = await execute_tool(turn, "bench__ping", text="482 913")
        assert "482" not in echo.summary
        done = await execute_tool(turn, "complete", success=True, message="482913")
        assert done == Completion(True, "***", None)
    assert "482913" not in (rec.run_dir / "steps.jsonl").read_text()


@pytest.mark.parametrize("base", [Extension, PhoneNumber], ids=["structural", "nominal"])
def test_instance_attribute_cannot_expose_phone_number_send(monkeypatch, base):
    class Number(base):
        phone_number = None

        async def messages(self, *, after: datetime | None = None) -> list[SmsMessage]:
            return []

        async def wait_for_code(
            self, *, sender: str | None = None, timeout: float = 60, after: datetime | None = None
        ) -> str:
            return "482913"

        @function(name="deliver")
        async def send(self, to: str, text: str) -> SmsMessage:
            pytest.fail("Sending must not reach the service")

    number = Number(name="sms")
    monkeypatch.setattr(number, "send", None)
    assert "sms__deliver" not in registry(fake_device(), number).by_name


@pytest.mark.anyio
async def test_mailbox_public_send_name_stays_blocked():
    class Outbox(Inbox):
        @function(name="send")
        async def deliver(self) -> None:
            pytest.fail("Sending must not reach the service")

        @function
        async def forward(self) -> None:
            await self.deliver()

    async with fake_device() as phone:
        tools = registry(phone, Outbox())
        assert "email__send" not in tools.by_name
        assert not (
            await execute_tool(Turn(device=phone, registry=tools), "email__forward")
        ).success


@pytest.mark.anyio
@pytest.mark.parametrize(
    "descriptor", [None, staticmethod, classmethod], ids=["plain", "static", "class"]
)
async def test_mailbox_public_messages_name_redacts_result(descriptor):
    class History(Inbox):
        @function(name="messages")
        async def fetch(self) -> list[str]:
            return ["Verification code: 482913"]

        @function
        async def forward(self) -> list[str]:
            return await self.fetch()

    if descriptor is not None:

        async def wait_for_code(*args) -> str:
            return "482913"

        History.wait_for_code = descriptor(wait_for_code)

    async with fake_device() as phone:
        tools = registry(phone, History())
        turn = Turn(device=phone, registry=tools)
        assert tools.is_sensitive_choice("email__messages")
        assert not (await execute_tool(turn, "email__forward")).success
        result = await execute_tool(turn, "email__messages")
        assert result.success and "482913" not in result.summary
        assert tools.take_verification_feedback() == ["Verification codes: 482913"]


def test_redacted_selection_masks_registered_code_in_tool_id_without_changing_original():
    tools = registry(fake_device(), Bench())
    code = "482913"
    tools.redactor.remember_codes(code)
    chosen = ToolSelection(
        tool_id=f"id-{code}-end", tool_name="bench__ping", tool_kwargs={"text": "ready"}
    )
    [safe], _ = tools.redact_selection([chosen], None)
    assert safe.tool_id == "id-***-end"
    assert chosen.tool_id == f"id-{code}-end"


@pytest.mark.anyio
async def test_bad_args_never_write_a_row_and_nested_dispatch_is_guarded(tmp_path):
    seen = []

    class Parent(Bench):
        @function
        async def nested(self) -> bool:
            """Call another declared tool once."""
            await self.ping("ready")
            return False

        @function
        async def broken(self) -> None:
            """Fail inside the call."""
            raise RuntimeError("fixture failure")

    async with fake_device() as phone, ActionRecording(phone, runs_dir=tmp_path) as rec:
        tools = registry(phone, Parent(), recorder=rec)
        turn = Turn(device=phone, registry=tools)
        with tool_dispatch_guard(lambda info: seen.append(info.canonical_name)):
            assert not (await execute_tool(turn, "bench__ping", text=4)).success
            assert not (await execute_tool(turn, "bench__nested")).success
            assert not (await execute_tool(turn, "bench__broken")).success
    assert seen == ["bench.nested", "bench.ping", "bench.broken"]
    rows = [json.loads(row) for row in (rec.run_dir / "steps.jsonl").read_text().splitlines()]
    assert [(row["ok"], row["error"]) for row in rows] == [
        (False, "returned_false"),
        (False, "ToolInvocationError"),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("send_name", ["send", "deliver"])
async def test_nested_verification_reads_and_sends_are_not_available(send_name):
    class Recovery(Inbox):
        @function(name="fetch_pin")
        async def wait_for_code(self) -> str:
            """Simulate a verification read."""
            pytest.fail("Nested verification must not reach the service")

        @function(name=send_name)
        async def send(self) -> None:
            """Simulate a billable dispatch."""
            pytest.fail("Sending must not reach the service")

        @function
        async def attempt(self) -> str:
            """Attempt a forbidden nested verification read."""
            return await self.wait_for_code()

        @function
        async def outbound(self) -> None:
            """Attempt a forbidden nested send."""
            await self.send()

    async with fake_device() as phone:
        tools = registry(phone, Recovery(name="recovery"))
        turn = Turn(device=phone, registry=tools)
        assert f"recovery__{send_name}" not in tools.by_name
        assert not (await execute_tool(turn, "recovery__attempt")).success
        assert not (await execute_tool(turn, "recovery__outbound")).success
        assert tools.take_verification_feedback() == []


@pytest.mark.anyio
async def test_local_extension_send_is_model_callable():
    class LocalOutbox(Extension):
        default_name = "email"

        @function
        async def send(self, text: str) -> str:
            """Send a label to an in-memory display."""
            return f"Displayed {text}"

    async with fake_device() as phone:
        tools = registry(phone, LocalOutbox())
        assert "email__send" in tools.by_name
        result = await execute_tool(Turn(device=phone, registry=tools), "email__send", text="ready")
        assert result.success and "Displayed ready" in result.summary


@pytest.mark.anyio
async def test_native_deep_link_rejects_dangerous_or_credential_bearing_urls():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, native_names={"open_deep_link"})
        turn = Turn(device=phone, registry=tools)
        for url in ("file:///outside", "javascript:invalid", "https://user:pass@example.invalid"):
            result = await execute_tool(turn, "open_deep_link", deep_link=url)
            assert not result.success and url not in result.summary
        assert driver.calls == []
        assert (
            await execute_tool(turn, "open_deep_link", deep_link="https://example.invalid")
        ).success
        assert [entry[0] for entry in driver.calls] == ["open_deep_link"]


def test_validation_summary_omits_input_controlled_keys_and_values():
    class Address(BaseModel):
        model_config = ConfigDict(extra="forbid")
        city: str

    class Order(BaseModel):
        addresses: list[Address]
        tags: dict[str, int]

    with pytest.raises(ValidationError) as caught:
        Order.model_validate(
            {
                "addresses": [{"city": 5, "fixture-extra": True}],
                "tags": {"fixture-key": "fixture-value"},
            }
        )
    summary = tool_error_summary(caught.value, Order)
    assert "addresses.0.city:" in summary
    assert "tags.*:" in summary
    assert "fixture" not in summary


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str


class Parcel(BaseModel):
    address: Optional[Annotated[Address, AfterValidator(lambda address: address)]] = None
    value: int | str = 0
    stops: Union[tuple[Address, int], list[str]]
    tags: Mapping[str, int]


def test_validation_summary_uses_schema_fields_not_input_keys():
    with pytest.raises(ValidationError) as caught:
        Parcel.model_validate(
            {
                "address": {"city": 5, "fixture-extra": True},
                "value": [1],
                "stops": [{"city": 3}, 7],
                "tags": {"k": "unknown"},
            }
        )
    summary = tool_error_summary(caught.value, Parcel)
    assert "address.city:" in summary
    assert "stops.0.city:" in summary
    assert "tags.*:" in summary
    assert "fixture-extra" not in summary


@pytest.mark.parametrize(
    "field,key,nested,path",
    [
        (Field(validation_alias=AliasChoices("innerA", "innerB")), "innerB", False, "innerB"),
        (Field(validation_alias=AliasPath("items", 0)), "items", True, "items.0"),
        (
            Field(validation_alias=AliasChoices("innerA", AliasPath("items", 0))),
            "items",
            True,
            "items.0",
        ),
        (Field(alias="innerB"), "innerB", False, "innerB"),
    ],
)
def test_validation_summary_keeps_alias_paths_but_omits_extra_keys(field, key, nested, path):
    class Outer(BaseModel):
        inner: Address = field

    class Output(BaseModel):
        outer: Outer

    value = {"city": "Berlin", "fixture-extra": True}
    with pytest.raises(ValidationError) as caught:
        Output.model_validate({"outer": {key: [value] if nested else value}})
    summary = tool_error_summary(caught.value, Output)
    assert summary == f"outer.{path}.*: Extra inputs are not permitted"


def test_validation_summary_keeps_field_paths_inside_ordinary_unions():
    class Output(BaseModel):
        target: Annotated[Address, AfterValidator(lambda address: address)] | list[Address]
        value: int | str

    with pytest.raises(ValidationError) as caught:
        Output.model_validate({"target": {"city": 3}, "value": [1]})
    assert "target.city:" in tool_error_summary(caught.value, Output)


class Primary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["a"]
    count: int


class Secondary(BaseModel):
    kind: Literal["b"]
    fixture_extra: str = ""


class Tagged(BaseModel):
    choice: Primary | Secondary = Field(discriminator="kind")


def test_discriminated_union_summary_keeps_fields_but_omits_extra_keys():
    with pytest.raises(ValidationError) as caught:
        Tagged.model_validate({"choice": {"kind": "a", "count": "bad", "fixture_extra": 1}})
    summary = tool_error_summary(caught.value, Tagged)
    assert "choice.count:" in summary
    assert "fixture_extra" not in summary


class BrokenOffset(tzinfo):
    def utcoffset(self, dt):
        raise ValueError("fixture-echo")


class BrokenAttribute:
    @property
    def amount(self):
        raise ValueError("fixture-echo")


class AttributeModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    amount: int


class AssignmentModel(BaseModel):
    model_config = ConfigDict(validate_assignment=True)
    amount: int = 0


def assign_unknown_attribute(name):
    setattr(AssignmentModel(), name, 1)


class BrokenMapping(Mapping):
    def __getitem__(self, key):
        raise KeyError(key)

    def __iter__(self):
        raise ValueError("fixture-echo")

    def __len__(self):
        return 1


def broken_iterable():
    yield 1
    raise ValueError("fixture-echo")


def test_custom_validation_message_does_not_echo_the_input():
    class Output(BaseModel):
        code: str

        @field_validator("code")
        @classmethod
        def validate_code(cls, value: str) -> str:
            raise PydanticCustomError("custom_code", "Bad code {value}", {"value": value})

    with pytest.raises(ValidationError) as caught:
        Output.model_validate({"code": "fixture-secret"})
    [issue] = caught.value.errors(include_input=False, include_context=False)
    assert issue["msg"] == "Bad code fixture-secret"
    assert tool_error_summary(caught.value, Output) == "code: Invalid value"


@pytest.mark.parametrize(
    ("validate", "value", "error_type", "echo"),
    [
        (
            Tagged.model_validate,
            {"choice": {"kind": "fixture-echo"}},
            "union_tag_invalid",
            "fixture-echo",
        ),
        (AttributeModel.model_validate, BrokenAttribute(), "get_attribute_error", "fixture-echo"),
        (assign_unknown_attribute, "fixture-echo", "no_such_attribute", "fixture-echo"),
        (
            TypeAdapter(dict[str, int]).validate_python,
            BrokenMapping(),
            "mapping_type",
            "fixture-echo",
        ),
        (
            TypeAdapter(list[int]).validate_python,
            broken_iterable(),
            "iteration_error",
            "fixture-echo",
        ),
        (TypeAdapter(UUID).validate_python, "x" + "0" * 35, "uuid_parsing", "`x`"),
        (
            TypeAdapter(bytes, config=ConfigDict(val_json_bytes="hex")).validate_json,
            '"z1"',
            "bytes_invalid_encoding",
            "'z'",
        ),
        (
            SchemaValidator(core_schema.datetime_schema(tz_constraint=0)).validate_python,
            "2020-01-01T00:00:00+02:34",
            "timezone_offset",
            "9240",
        ),
        (
            TypeAdapter(AwareDatetime).validate_python,
            datetime(2020, 1, 1, tzinfo=BrokenOffset()),
            "datetime_object_invalid",
            "fixture-echo",
        ),
    ],
)
def test_summary_does_not_echo_input_or_input_originated_exceptions(
    validate, value, error_type, echo
):
    with pytest.raises(ValidationError) as caught:
        validate(value)
    [issue] = caught.value.errors(include_input=False, include_context=False)
    assert issue["type"] == error_type
    assert echo in issue["msg"]
    assert echo not in tool_error_summary(caught.value)
