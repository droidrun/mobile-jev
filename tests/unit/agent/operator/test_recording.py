import asyncio
import json
from types import SimpleNamespace

import pytest
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.models.results import ExecutionResult
from mobilerun.utils.redaction import Redactor
from mobilerun_core import ActionHooksAlreadyInstalledError
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import StartEvent, StopEvent

from mobilerun_agents.agent.operators.consumers import execute_workflow
from mobilerun_agents.agent.operators.recording import RecordingOperator, recording_session
from mobilerun_agents.agent.workflows.resources import SessionResource
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import FakeDriver, fake_device


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("shared_redactor", [False, True])
async def test_recording_operator_rejects_vault_bound_to_another_device(shared_redactor):
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone_a, fake_device() as phone_b:
        vault = DictCredentials({"login": "synthetic-value"}, device=phone_a)
        executions = []

        class VaultOperator(RecordingOperator):
            async def _execute(self, device, instruction, **kwargs):
                executions.append(device)
                await vault.type_secret("login")
                return ExecutionResult(success=True, device=device.device_id)

        operator = VaultOperator(extensions=[vault])
        options = {"redactor": Redactor()} if shared_redactor else {}
        with pytest.raises(ExtensionBindError, match="bound to a different device"):
            await operator.do(phone_b, "Enter a saved credential", **options)

        assert executions == []
        assert [verb for verb, _, _ in driver.calls] == []


@pytest.mark.parametrize(
    ("explicit", "env", "yaml", "expected"),
    [
        (True, "false", False, True),
        (False, "true", True, False),
        (None, "true", False, True),
        (None, "false", True, False),
        (None, None, True, True),
        (None, None, False, False),
    ],
)
@pytest.mark.anyio
async def test_recording_precedence(monkeypatch, tmp_path, explicit, env, yaml, expected):
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED", raising=False)
    if env is not None:
        monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", env)
    phone = fake_device()
    path = tmp_path / "agents.yaml"
    path.write_text(f"recording:\n  enabled: {str(yaml).lower()}\n")
    config = ConfigLoader.load(str(path))
    async with recording_session(phone, explicit, config) as (recorder, _, owned):
        assert owned is expected
        if expected:
            assert recorder.device is phone
        else:
            assert recorder is None


@pytest.mark.parametrize("stored", [True, False])
def test_saving_or_updating_config_does_not_persist_env_override(monkeypatch, tmp_path, stored):
    path = tmp_path / "agents.yaml"
    path.write_text(f"recording:\n  enabled: {str(stored).lower()}\n")
    monkeypatch.setattr(ConfigLoader, "get_user_config_path", lambda: path)
    monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", str(not stored).lower())
    config = ConfigLoader.load()
    assert config.recording.enabled is not stored
    ConfigLoader.save(config)
    ConfigLoader.update(lambda value: setattr(value.agent, "max_steps", 9))
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED")
    reloaded = ConfigLoader.load()
    assert reloaded.recording.enabled is stored and reloaded.agent.max_steps == 9


@pytest.mark.anyio
async def test_explicit_borrowing_preserves_hooks_and_respects_parent_scope(tmp_path):
    phone = fake_device()
    recorder = ActionRecording(phone, runs_dir=tmp_path)
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with recorder:
        with pytest.raises(ActionHooksAlreadyInstalledError):
            async with recording_session(phone, True, config):
                pytest.fail("An unannounced recorder must not be replaced")
        async with recording_session(phone, True, config, recorder=recorder) as session:
            assert session == (recorder, recorder.redactor, False)
            with recorder.collect_steps() as ids:
                await phone.tap(10, 20)
        assert ids == [1]
        with recording_scope(enabled=False):
            async with recording_session(phone, True, config, recorder=recorder) as session:
                assert session == (None, recorder.redactor, False)
                await phone.tap(10, 20)
        await phone.tap(10, 20)
        assert recorder.step_index == 2


@pytest.mark.anyio
async def test_wrong_handle_rejects_borrowed_recorder(tmp_path):
    phone = fake_device()
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with ActionRecording(fake_device(), runs_dir=tmp_path) as recorder:
        with pytest.raises(ValueError, match="same device"):
            async with recording_session(phone, True, config, recorder=recorder):
                pytest.fail("Borrowed a recorder from another phone")


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_auto_recorder_records_action_without_observing_device(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with recording_session(phone, None, config) as (recorder, redactor, owned):
        assert recorder is not None and recorder.device is phone and owned
        assert recorder.redactor is redactor
        await phone.type("fixture")
        recorder.finish("succeeded")
    assert [name for name, _, _ in driver.calls] == ["input_text"]
    folder = recorder.run_dir
    assert folder is not None
    assert {path.name for path in folder.iterdir()} == {"run.json", "steps.jsonl"}
    step = json.loads((folder / "steps.jsonl").read_text())
    assert step["action"] == "type"
    assert step["args"]["text"] == "fixture"
    assert step["ok"] is True
    assert step["started_at"] <= step["finished_at"]
    assert not any(step.get(key) for key in ("before", "after", "screens"))


@pytest.mark.anyio
async def test_full_evidence_records_sensitive_screen_and_isolates_taint(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    phone = fake_device()
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with recording_session(phone, True, config, full_evidence=True) as session:
        recorder, redactor, _ = session
        assert isinstance(recorder, ScreenRecording)
        redactor.mark_sensitive()
        await phone.tap(10, 20)
    row = json.loads((recorder.run_dir / "steps.jsonl").read_text())
    assert (recorder.run_dir / row["screens"]["after"]["png"]).is_file()
    async with recording_session(phone, False, config) as (_, next_redactor, _):
        assert isinstance(next_redactor, Redactor) and not next_redactor.sensitive_ui


@pytest.mark.anyio
@pytest.mark.parametrize("end", ["cancelled", "failed", "borrowed"])
async def test_workflow_interruption_preserves_rows_and_respects_recorder_ownership(
    end, monkeypatch, tmp_path
):
    from mobilerun_agents.agent.memory.memory import RunMemory

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    phone = fake_device()
    config = MobileConfig()
    config.analytics.enabled = config.tracing.enabled = False
    started = asyncio.Event()

    class BlockingWorkflow(Workflow):
        @step
        async def start(self, ev: StartEvent, session: SessionResource) -> StopEvent:
            assert session.device is phone
            await session.device.tap(10, 20)
            started.set()
            await asyncio.Future()
            return StopEvent()

    async def run(recorder=None):
        await execute_workflow(
            BlockingWorkflow,
            config,
            phone,
            "test",
            (),
            None,
            1,
            0.2 if end == "failed" else None,
            lambda: RunMemory.for_executor(config, "android"),
            recorder=recorder,
        )

    async def cancel(recorder=None):
        task = asyncio.create_task(run(recorder))
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    if end == "borrowed":
        async with ActionRecording(phone, runs_dir=tmp_path) as recorder:
            await cancel(recorder)
            await phone.tap(11, 21)
            assert recorder.step_index == 2
            recorder.finish("succeeded")
        expected = "succeeded"
    elif end == "cancelled":
        await cancel()
        expected = "cancelled"
    else:
        with pytest.raises(TimeoutError, match="Workflow timed out"):
            await run()
        expected = "failed"
    [manifest] = tmp_path.glob("*/run.json")
    assert json.loads(manifest.read_text())["status"] == expected
    rows = (manifest.parent / "steps.jsonl").read_text().splitlines()
    assert [json.loads(row)["i"] for row in rows] == ([1, 2] if end == "borrowed" else [1])


@pytest.mark.anyio
async def test_typed_output_is_serialized_only_after_masking_borrowed_values(tmp_path):
    from mobilerun_agents.agent.events import Finished
    from mobilerun_agents.agent.memory.memory import RunMemory
    from mobilerun_agents.agent.workflows.core.state import Outcome, TerminalStatus

    class Answer(BaseModel):
        values: dict[str, str]

    secret = "fixture-password"

    class SyntheticWorkflow(Workflow):
        @step
        async def start(self, ctx: Context, ev: StartEvent) -> StopEvent:
            outcome = Outcome(
                status=TerminalStatus(
                    success=True, reason="complete", message=f"Password {secret}"
                ),
                output={"values": {secret: secret}},
            )
            ctx.write_event_to_stream(Finished(steps=1))
            return StopEvent(result=outcome)

    phone = fake_device()
    config = MobileConfig()
    config.analytics.enabled = config.tracing.enabled = False
    async with ActionRecording(phone, runs_dir=tmp_path) as recorder:
        recorder.redactor.remember_sensitive(secret)
        result = await execute_workflow(
            SyntheticWorkflow,
            config,
            phone,
            "Read credential",
            (),
            Answer,
            1,
            None,
            lambda: RunMemory.for_executor(config, "android"),
            recorder=recorder,
        )
    assert result.success and result.answer == "Password ***"
    assert result.output == Answer(values={"***": "***"})
    assert secret not in result.model_dump_json()


@pytest.mark.parametrize("initial_env", [None, "true", "false"])
def test_loader_does_not_reapply_env_to_context_override(monkeypatch, tmp_path, initial_env):
    path = tmp_path / "agents.yaml"
    path.write_text("recording:\n  enabled: true\n")
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED", raising=False)
    if initial_env is not None:
        monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", initial_env)
    resolved = ConfigLoader.load(str(path))
    monkeypatch.setenv(
        "MOBILERUN_AGENT_RECORDING_ENABLED", str(not resolved.recording.enabled).lower()
    )
    with ConfigLoader.override(resolved):
        assert ConfigLoader.load() is resolved
        assert ConfigLoader.load(str(path)).recording.enabled is not resolved.recording.enabled
