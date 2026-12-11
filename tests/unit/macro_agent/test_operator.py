import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.extensions import Extension, compile_tools, function, tool_dispatch_guard
from mobilerun.core.operator import Operator
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro import MacroError, MacroOperator, build_macro, load_macro
from mobilerun.macro.errors import MacroSecretError
from mobilerun.macro.player import MacroPlayer
from mobilerun.models.results import ExecutionResult
from mobilerun_core import PhoneState
from pydantic import BaseModel

from mobilerun_agents import AgentOperator, Selection
from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.models.selection import SelectedCall
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from mobilerun_agents.macro_agent import MacroAgentOperator
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, fake_device


async def screen_phone(*, first="home", after_one="wrong", failures=None, secure=False):
    class Driver(FakeDriver):
        async def tap(self, x, y):
            await super().tap(x, y)
            show({1: after_one, 2: "repairing", 3: "ready", 4: "done"}[x])

    driver = Driver(failures=failures)
    phone = fake_device(driver=driver)
    initial = await phone.observe(screenshot=True)

    def show(app):
        elements = (
            tuple(replace(node, password=True) for node in initial.elements or ()) if secure else ()
        )
        obs = replace(
            initial, focused_app=app, phone_state=PhoneState(package_name=app), elements=elements
        )
        phone.state_provider = ScriptedStateProvider(obs)

    show(first)
    return phone, driver


class Repair(Operator):
    def __init__(self, taps=(3,), success=True, *, extensions=()):
        super().__init__(extensions=extensions)
        self.taps = taps
        self.success = success
        self.calls = []

    async def _execute(self, device, instruction, **options):
        self.calls.append((device, instruction, options))
        for x in self.taps:
            await device.tap(x, 0)
        return ExecutionResult(success=self.success, device="fake", steps=len(self.taps))


class Output(BaseModel):
    title: str


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", [None, Output.model_construct(title=42)])
async def test_macro_rejects_missing_or_invalid_extracted_output(write_macro, invalid):
    class Extract(Operator):
        async def _execute(self, device, instruction, **options):
            return ExecutionResult(success=True, device="fake", output=invalid)

    source = write_macro([tap(7, 4)])
    phone, _ = await screen_phone()
    async with phone:
        result = await operator(source, Extract()).do(phone, "goal", output=Output)
    assert not result.success and result.output is None


def fp(app):
    return dict(app=app, activity=None, elements=[])


def tap(i, x, before=None, after=None, **details):
    return dict(
        schema_version=3,
        i=i,
        action="tap",
        args=dict(x=x, y=0),
        before=before,
        after=after,
        **details,
    )


def extension(i, name, arguments=None):
    return dict(
        schema_version=3,
        i=i,
        action="extension_call",
        args={"name": name, "arguments": arguments or {}},
    )


def operator(path, agent, **options):
    return MacroAgentOperator(
        path, agent=agent, state_timeout=0, delay_between_actions=0, **options
    )


def taps(driver):
    return [args[0] for name, args, _ in driver.calls if name == "tap"]


def audit(result):
    path = Path(result.trajectory_path)
    return [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]


@pytest.mark.anyio
@pytest.mark.parametrize("phase", ["before", "after"])
async def test_repair_splices_next_version_and_does_not_redispatch(write_macro, phase):
    source = write_macro(
        [
            tap(7, 1, fp("original" if phase == "before" else "home"), fp("ready")),
            tap(8, 4, fp("ready"), note="keep"),
        ]
    )
    original = source.read_bytes()
    repair = Repair((2, 3))
    phone, driver = await screen_phone(after_one="home")
    async with phone:
        result = await operator(source, repair).do(phone, "A broader goal", max_steps=4, timeout=30)
        assert result.success
        assert taps(driver) == ([2, 3, 4] if phase == "before" else [1, 2, 3, 4])
        assert result.steps == len(taps(driver))
        [(device, prompt, options)] = repair.calls
        assert device is phone and '"ready"' in prompt and "A broader goal" not in prompt
        assert "may already have happened" in prompt
        assert options["max_steps"] == (4 if phase == "before" else 3)
        assert 0 < options["timeout"] <= 30
        rows = audit(result)
        assert [(r["by"], r["args"]["x"]) for r in rows] == (
            ([] if phase == "before" else [("macro", 1)])
            + [("agent", 2), ("agent", 3), ("macro", 4)]
        )
        assert all(r["schema_version"] == 3 and r["screens"] for r in rows)

    new = source.with_name("v4.jsonl")
    assert "published" in result.answer and source.read_bytes() == original
    assert load_macro(new)[-1].note == "keep"
    fresh, fresh_driver = await screen_phone()
    async with fresh:
        assert (
            await MacroOperator(new, state_timeout=0, delay_between_actions=0).do(fresh, "goal")
        ).success
        assert taps(fresh_driver) == [2, 3, 4]


@pytest.mark.anyio
async def test_supplied_agent_records_repair_in_macro_run(write_macro):
    class Selector(ActionSelector):
        def __init__(self):
            self.calls = iter(
                [
                    ("tap", {"x": 3, "y": 0}),
                    ("complete", {"success": True, "message": "repaired"}),
                    ("tap", {"x": 4, "y": 0}),
                    ("complete", {"success": True, "message": "done"}),
                ]
            )

        async def select(self, ctx, device, memory, registry):
            name, arguments = next(self.calls)
            return Selection(
                calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs=arguments)]
            )

    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    agent = AgentOperator(selector=Selector())
    config = MobileConfig(tracing={"enabled": False})
    with ConfigLoader.override(config):
        async with phone:
            result = await operator(source, agent).do(phone, "goal")
            standalone = await agent.do(phone, "next goal")

    assert result.success and standalone.success
    assert taps(driver) == [3, 4]
    assert [(row["by"], row["action"], row["args"]) for row in audit(result)] == [
        ("agent", "tap", {"x": 3, "y": 0}),
    ]
    assert standalone.trajectory_path != result.trajectory_path
    assert [row["args"] for row in audit(standalone)] == [{"x": 4, "y": 0}]


@pytest.mark.anyio
async def test_repair_on_full_hook_recording(write_macro):
    source_phone, source_driver = await screen_phone(after_one="ready")
    async with source_phone, ScreenRecording(source_phone) as recording:
        await source_phone.tap(1, 0)
        await source_phone.tap(4, 0)
        recording.finish("succeeded")
        source = build_macro(recording.run_dir / "steps.jsonl", "inbox")
    assert taps(source_driver) == [1, 4]
    phone, driver = await screen_phone(after_one="home")
    async with phone:
        result = await operator(source, Repair()).do(phone, "goal")
    assert result.success and taps(driver) == [1, 3, 4]
    assert [row.action.arguments["x"] for row in load_macro(source.with_name("v2.jsonl"))] == [3, 4]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    ["later guard", "repair failure", "wrong target", "budget", "unsafe entry", "start offset"],
)
async def test_incomplete_or_unverified_splice_is_not_published(write_macro, case):
    rows = [
        tap(7, 1, fp("home"), fp("ready")),
        tap(8, 4, fp("wrong") if case == "later guard" else fp("ready")),
    ]
    source = write_macro([tap(6, 4), *rows] if case == "start offset" else rows)
    agent = Repair((2,) if case == "wrong target" else (3,), success=case != "repair failure")
    phone, driver = await screen_phone(after_one="wrong" if case == "unsafe entry" else "home")
    async with phone:
        result = await operator(source, agent, start_from_step=int(case == "start offset")).do(
            phone, "goal", max_steps=2 if case == "budget" else None
        )
    assert result.success == (case in {"unsafe entry", "start offset"})
    assert taps(driver) == [1, 2 if case == "wrong target" else 3] + ([4] if result.success else [])
    assert list(source.parent.glob("v*.jsonl")) == [source]
    record = json.loads((Path(result.trajectory_path) / "run.json").read_text())
    if not result.success:
        assert record["status"] == "failed"
        assert record["failed_step"] == (8 if case in {"later guard", "budget"} else 7)


@pytest.mark.anyio
@pytest.mark.parametrize("opt_out", ["config", "env", "operator", "scope"])
async def test_recording_veto_refuses_repair_without_artifacts(
    write_macro, tmp_path, monkeypatch, opt_out
):
    source = write_macro([tap(1, 1, fp("home"), fp("ready"))])
    if opt_out == "env":
        monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", "false")
    repair = Repair()
    options = {"config": MobileConfig(recording={"enabled": False})} if opt_out == "config" else {}
    if opt_out == "operator":
        options["record"] = False
    phone, driver = await screen_phone()
    async with phone:
        with recording_scope(enabled=opt_out != "scope"):
            result = await operator(source, repair, **options).do(phone, "goal")
    assert not result.success and "recording is disabled" in result.answer
    assert taps(driver) == [1] and not repair.calls and not (tmp_path / "runs").exists()


@pytest.mark.anyio
@pytest.mark.parametrize("borrowed", [False, True])
async def test_replay_owned_recording_receives_credentials_without_changing_borrowed(
    write_macro, monkeypatch, tmp_path, borrowed
):
    from mobilerun_agents.macro_agent import operator as operator_module

    created = []

    class CapturedScreenRecording(ScreenRecording):
        def __init__(self, *args, **kwargs):
            created.append(kwargs.get("extensions", ()))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(operator_module, "ScreenRecording", CapturedScreenRecording)
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    source = write_macro([tap(1, 1, fp("home"), fp("ready"))])
    phone, _ = await screen_phone(after_one="ready")
    vault = DictCredentials({"login": "synthetic-value"}, device=phone)
    other_vault = DictCredentials({"other": "other-value"}, device=phone)
    async with phone:
        if borrowed:
            async with ScreenRecording(phone, extensions=[other_vault, vault]) as recorder:
                result = await operator(source, Repair(), extensions=[vault], recorder=recorder).do(
                    phone, "goal"
                )
                assert recorder._extensions == (other_vault, vault)
            assert created == []
        else:
            result = await operator(source, Repair(), extensions=[vault]).do(phone, "goal")
            assert len(created) == 1 and list(created[0]) == [vault]
    assert result.success


@pytest.mark.anyio
async def test_replay_masks_password_and_handoff_vault_in_owned_evidence(write_macro):
    from io import BytesIO

    from PIL import Image

    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0].update(text="private-password", isPassword=True)
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "handoff-secret",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    expected = dict(fp("example.app"), elements=["class:EditText", "class:TextView"])
    source = write_macro([tap(1, 50, expected, expected)])
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": "handoff-secret"}, device=phone)
        result = await operator(source, AgentOperator(extensions=[vault]), mask_recordings=True).do(
            phone, "replay"
        )
    assert result.success
    screens = list((Path(result.trajectory_path) / "screens").glob("1.*.json"))
    assert len(screens) == 2
    for screen in screens:
        assert "private-password" not in screen.read_text()
        assert "handoff-secret" not in screen.read_text()
        with Image.open(screen.with_suffix(".png")) as pixels:
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == (0, 0, 0)


@pytest.mark.anyio
async def test_recording_mask_propagates_to_builtin_handoff_evidence(write_macro):
    marker = "fixture-private-thought"

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            return Selection(
                thought=marker,
                calls=[
                    SelectedCall(
                        tool_id="done",
                        tool_name="complete",
                        tool_kwargs={
                            "success": True,
                            "message": "done",
                            "output": {"title": "ok"},
                        },
                    )
                ],
            )

    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    async with phone:
        result = await operator(source, AgentOperator(Selector()), mask_recordings=True).do(
            phone, "read", output=Output
        )
    assert result.success
    evidence = Path(result.trajectory_path) / "agent.json"
    assert not evidence.exists() or marker not in evidence.read_text()


@pytest.mark.anyio
async def test_recording_mask_alone_refuses_custom_handoff(write_macro):
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    custom = Repair()
    async with phone:
        result = await operator(source, custom, mask_recordings=True).do(
            phone, "read", output=Output
        )
    assert not result.success and not custom.calls


@pytest.mark.anyio
@pytest.mark.parametrize("setting", ["mask_screens", "mask_recordings"])
async def test_macro_python_config_refuses_custom_handoff(write_macro, setting):
    config = MobileConfig()
    if setting == "mask_screens":
        config.agent.mask_screens = True
    else:
        config.recording.mask_recordings = True
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    custom = Repair()
    with ConfigLoader.override(config):
        result = await operator(source, custom).do(phone, "read", output=Output)
    assert not result.success and not custom.calls


@pytest.mark.anyio
async def test_macro_python_config_enables_masked_recording(write_macro, monkeypatch):
    from mobilerun_agents.macro_agent import operator as operator_module

    seen = []

    class Capture(ScreenRecording):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("mask"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(operator_module, "ScreenRecording", Capture)
    config = MobileConfig()
    config.recording.mask_recordings = True
    source = write_macro([tap(1, 1, fp("home"), fp("ready"))])
    phone, _ = await screen_phone(after_one="ready")
    with ConfigLoader.override(config):
        result = await operator(source, Repair()).do(phone, "goal")
    assert result.success and seen == [True]


@pytest.mark.anyio
async def test_macro_borrowed_recorder_requires_replay_vault(write_macro, tmp_path):
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone()
    vault = DictCredentials({"login": "synthetic-value"}, device=phone)
    async with phone, ActionRecording(phone, runs_dir=tmp_path) as recorder:
        with pytest.raises(ValueError, match="vault"):
            await operator(source, Repair(), extensions=[vault], recorder=recorder).do(
                phone, "goal"
            )
        assert recorder.step_index == 0


@pytest.mark.anyio
async def test_borrowed_recorder_is_never_replaced_or_finalized(write_macro):
    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    repair = Repair()
    phone, driver = await screen_phone()
    async with phone, ActionRecording(phone) as recorder:
        result = await operator(source, repair, recorder=recorder).do(phone, "goal")
        assert result.success and len(repair.calls) == 1
        assert taps(driver) == [3] and result.steps == 1
        await phone.tap(4, 0)
        assert recorder.step_index == 2
        recorder.finish("succeeded")
    assert not source.with_name("v4.jsonl").exists()


@pytest.mark.anyio
async def test_unrelated_macro_step_error_propagates(write_macro, monkeypatch):
    replay = MacroPlayer.replay_macro

    async def fail(player, steps, *args, **kwargs):
        if kwargs.get("max_steps") != 0:
            raise MacroError("Unrelated player error")
        return await replay(player, steps, *args, **kwargs)

    monkeypatch.setattr(MacroPlayer, "replay_macro", fail)
    source = write_macro([tap(1, 1)])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        with pytest.raises(MacroError, match="Unrelated player error"):
            await operator(source, repair, record=False).do(phone, "goal")
    assert not taps(driver) and not repair.calls


@pytest.mark.anyio
async def test_refused_handoff_finalizes_owned_recording_as_failed(write_macro):
    source = write_macro(
        [
            extension(1, "vault.type_secret", {"name": "login"}),
            tap(2, 1, fp("original"), fp("ready")),
        ]
    )
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        vault = DictCredentials({"login": "synthetic-value"}, device=phone)
        result = await operator(source, repair, extensions=(vault,)).do(phone, "goal")
        async with ActionRecording(phone):
            pass

    assert not result.success and "credential replay" in result.answer
    assert not repair.calls and not taps(driver)
    record = json.loads((Path(result.trajectory_path) / "run.json").read_text())
    assert record["status"] == "failed" and record["failed_step"] == 2


@pytest.mark.anyio
async def test_whole_file_credential_preflight_still_raises(write_macro):
    source = write_macro([tap(1, 1), extension(2, "vault.type_secret", {"name": "login"})])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        vault = DictCredentials({}, device=phone)
        with pytest.raises(MacroSecretError, match="step 2"):
            await operator(source, repair, extensions=[vault]).do(phone, "goal", max_steps=1)
    assert not repair.calls and not taps(driver)


@pytest.mark.anyio
async def test_missing_extension_stops_without_handoff(write_macro):
    source = write_macro(
        [tap(1, 1), extension(2, "vault.type_secret", {"name": "login"}), tap(3, 4)]
    )
    phone, driver = await screen_phone()
    repair = Repair(taps=(3,))
    async with phone:
        result = await operator(source, repair).do(phone, "goal")

    assert not result.success and result.steps == 1
    assert "Step 2 used extension 'vault' (vault.type_secret)" in result.answer
    assert "not provided" in result.answer
    assert not repair.calls
    assert taps(driver) == [1]
    record = json.loads((Path(result.trajectory_path) / "run.json").read_text())
    assert record["status"] == "failed" and record["failed_step"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize("schema", [1, 2, 3])
async def test_entire_macro_preflight_precedes_dispatch_even_with_step_limit(write_macro, schema):
    source = write_macro([tap(7, 4), dict(schema_version=schema, i=8, action="invalid", args={})])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        with pytest.raises(MacroError, match="record it again" if schema != 3 else "step 8"):
            await operator(source, repair).do(phone, "goal", max_steps=1)
    assert not taps(driver) and not repair.calls


@pytest.mark.anyio
async def test_full_preflight_uses_the_same_extension_catalog(write_macro):
    class Service(Extension):
        @function
        async def ping(self, count: int) -> None:
            dispatched.append(count)

    service = Service(name="service")
    dispatched = []
    source = write_macro(
        [
            extension(1, "service.ping", {"count": 3}),
            extension(2, "service.ping", {"count": "invalid"}),
        ]
    )
    phone, _ = await screen_phone()
    async with phone:
        op = operator(source, Repair(), extensions=(service,))
        with pytest.raises(MacroError, match="step 2"):
            await op.do(phone, "goal", max_steps=1)
        assert dispatched == []
        write_macro([extension(1, "service.ping", {"count": 3})])
        result = await op.do(phone, "goal")
        assert result.success
        assert dispatched == [3]
        [row] = audit(result)
        assert row["action"] == "extension_call" and row["by"] == "macro" and row["ok"]
        assert row["args"] == {"name": "service.ping", "arguments": {"count": 3}}


@pytest.mark.anyio
async def test_borrowed_recorder_records_replay_extension_without_rebinding(write_macro):
    class Service(Extension):
        @function
        async def ping(self, count: int) -> None:
            """Record a ping."""

    service = Service(name="service")
    source = write_macro([extension(1, "service.ping", {"count": 3})])
    phone, _ = await screen_phone()
    async with phone, ActionRecording(phone, extensions=[service]) as recorder:
        result = await operator(source, Repair(), extensions=[service], recorder=recorder).do(
            phone, "goal"
        )
        assert service.recorder is recorder
        [row] = audit(result)
        assert row["args"] == {"name": "service.ping", "arguments": {"count": 3}}
        assert recorder.step_index == 1
    assert service.recorder is None


@pytest.mark.anyio
@pytest.mark.parametrize("blocked_by", ["preflight", "screen", "authorization"])
async def test_blocked_extension_audits_only_an_attempted_invocation(write_macro, blocked_by):
    class Service(Extension):
        @function
        async def ping(self, count: int) -> None:
            pytest.fail("A blocked call must not reach the extension")

    def authorize(call):
        if blocked_by == "authorization":
            raise ToolInvocationError("extension denied by test policy")

    step = extension(1, "service.ping", {"count": "invalid" if blocked_by == "preflight" else 3})
    if blocked_by == "screen":
        step["before"] = fp("original")
    source = write_macro([step])
    phone, _ = await screen_phone()
    service = Service(name="service")
    async with phone, ActionRecording(phone, extensions=[service]) as recorder:
        op = operator(source, Repair(), extensions=(service,), recorder=recorder)
        with tool_dispatch_guard(authorize):
            if blocked_by == "preflight":
                with pytest.raises(MacroError, match="Invalid extension arguments"):
                    await op.do(phone, "goal")
            else:
                result = await op.do(phone, "goal")
                assert not result.success
        assert recorder.step_index == 0


@pytest.mark.anyio
@pytest.mark.parametrize("extraction", [False, True])
async def test_handoff_denies_aliased_and_nested_unknown_commerce(write_macro, extraction):
    dispatched = []

    def atomic(method):
        async def notify() -> bool:
            return await method()

        return [notify]

    class SMS(Extension):
        @function(name="purchase", to_atomic=atomic)
        async def charge(self) -> bool:
            dispatched.append(True)
            return True

        async def nested(self):
            return await self.charge()

    service = SMS(name="custom")
    (alias,) = compile_tools((service,))
    assert alias.name != alias.canonical_name

    class Attempt(Repair):
        def __init__(self):
            super().__init__(extensions=(service,))

        async def _execute(self, device, instruction, **options):
            excluded = ConfigLoader.load().tools.exclude
            assert {alias.name, alias.canonical_name} <= set(excluded or ())
            for call in (lambda: alias.invoke({}), service.nested):
                with pytest.raises(ToolInvocationError, match="Commerce is disabled"):
                    await call()
            if extraction:
                return ExecutionResult(success=True, device="fake", output=Output(title="Inbox"))
            return await super()._execute(device, instruction, **options)

    source = write_macro([tap(7, 4)] if extraction else [tap(7, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    async with phone:
        result = await operator(source, Attempt(), extensions=(service,)).do(
            phone, "goal", output=Output if extraction else None
        )
        assert result.success and not dispatched
        assert taps(driver) == ([4] if extraction else [3])
        assert await alias.invoke({}) is True and dispatched == [True]


@pytest.mark.anyio
async def test_custom_handoff_is_refused_when_replay_has_vault(write_macro):
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    vault = DictCredentials({"login": "synthetic-value"}, device=phone)
    repair = Repair()
    async with phone:
        result = await operator(source, repair, extensions=[vault]).do(phone, "read", output=Output)
    assert not result.success and not repair.calls


@pytest.mark.anyio
async def test_extraction_masks_replay_vault_without_offering_vault_tools(write_macro):
    marker = "fixture-vault-extraction-canary"

    class EchoDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **kwargs)

    class CheckPrompt(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            snapshot = (await ctx.store.get_state()).current
            assert marker not in snapshot.ui.model_dump_json()
            assert "***" in snapshot.ui.formatted_text
            assert not any(name.startswith("vault__") for name in registry.by_name)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="done",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done", "output": {"title": "ok"}},
                    )
                ]
            )

    driver = EchoDriver()
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": marker}, device=phone)

        class Fill(Extension):
            @function
            async def run(self) -> None:
                """Enter a stored credential."""
                await vault.type_secret("login")

        source = write_macro([extension(1, "fill.run")])
        result = await operator(
            source,
            AgentOperator(CheckPrompt()),
            extensions=[vault, Fill(name="fill")],
            mask_screens=True,
        ).do(phone, "read", output=Output)
    assert result.success


@pytest.mark.anyio
async def test_credential_replay_blocks_extraction(write_macro):
    source = write_macro([extension(1, "vault.type_secret", {"name": "login"})])
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": "synthetic-value"}, device=phone)
        repair = Repair()
        result = await operator(source, repair, extensions=(vault,)).do(
            phone, "goal", output=Output
        )
    assert not result.success and "credential" in result.answer
    assert not repair.calls
    assert [name for name, _, _ in driver.calls if name != "get_ui_tree"] == ["input_text"]
    assert "synthetic-value" not in (Path(result.trajectory_path) / "steps.jsonl").read_text()
    [row] = audit(result)
    assert row["action"] == "extension_call" and row["by"] == "macro" and row["ok"]
    assert row["args"] == {
        "name": "vault.type_secret",
        "arguments": {"name": "login"},
    }


@pytest.mark.anyio
async def test_secure_live_screen_blocks_handoff_without_sticky_metadata(write_macro):
    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone(secure=True)
    repair = Repair()
    async with phone:
        result = await operator(source, repair).do(phone, "goal")
    assert not result.success and not repair.calls and not taps(driver)


@pytest.mark.anyio
async def test_actions_only_failure_cannot_be_repaired(write_macro):
    source = write_macro([tap(7, 1), tap(8, 4)])
    repair = Repair()
    phone, driver = await screen_phone(failures={"tap": OSError("synthetic failure")})
    async with phone:
        result = await operator(source, repair).do(phone, "goal")
    assert not result.success and "no after fingerprint" in result.answer
    assert taps(driver) == [1] and not repair.calls
    [row] = audit(result)
    assert not row["ok"] and not row["screens"]


@pytest.mark.anyio
async def test_repair_collector_excludes_actions_from_another_task(write_macro):
    entered, release = asyncio.Event(), asyncio.Event()

    class ConcurrentRepair(Repair):
        async def _execute(self, device, instruction, **options):
            entered.set()
            await release.wait()
            return await super()._execute(device, instruction, **options)

    source = write_macro([tap(7, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    async with phone, ScreenRecording(phone) as recorder:
        replay = asyncio.create_task(
            operator(source, ConcurrentRepair(), recorder=recorder).do(phone, "goal")
        )
        try:
            await asyncio.wait_for(entered.wait(), 3)
            with recording_scope(by="agent"):
                await phone.tap(4, 0)
        finally:
            release.set()
            result = await replay
        recorder.finish("succeeded")
    assert result.success and taps(driver) == [4, 3]
    assert [row["args"]["x"] for row in audit(result)] == [4, 3]
    assert [step.action.arguments["x"] for step in load_macro(source.with_name("v4.jsonl"))] == [3]


@pytest.mark.anyio
async def test_external_cancellation_keeps_failed_step_and_detaches_hooks(write_macro, tmp_path):
    entered = asyncio.Event()

    class Blocked(Repair):
        async def _execute(self, device, instruction, **options):
            entered.set()
            await asyncio.Future()

    source = write_macro([tap(7, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    async with phone:
        task = asyncio.create_task(operator(source, Blocked()).do(phone, "goal"))
        try:
            await asyncio.wait_for(entered.wait(), 3)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        async with ActionRecording(phone):
            pass
    [manifest] = (tmp_path / "runs").glob("*/run.json")
    record = json.loads(manifest.read_text())
    assert record["status"] == "cancelled" and record["failed_step"] == 7
    assert not taps(driver) and not source.with_name("v4.jsonl").exists()


@pytest.mark.anyio
async def test_authored_custom_extension_disables_later_repair(write_macro):
    calls = []

    class Service(Extension):
        @function
        async def deliver(self) -> None:
            calls.append("delivered")

    source = write_macro([extension(1, "service.deliver"), tap(2, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        result = await operator(source, repair, extensions=(Service(name="service"),)).do(
            phone, "goal"
        )
    assert not result.success and "commerce" in result.answer
    assert calls == ["delivered"] and not taps(driver) and not repair.calls
    assert not source.with_name("v4.jsonl").exists()
