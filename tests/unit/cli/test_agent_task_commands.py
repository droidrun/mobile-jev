import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from mobilerun_sdk.types import TaskGetTrajectoryResponse

from mobilerun_agents.cli.agent.group import agent


@pytest.mark.parametrize("command", ["status", "stop"])
def test_base_task_commands_are_not_available_under_agent(command):
    result = CliRunner().invoke(agent, ["task", command, "--help"])
    assert result.exit_code == 2
    assert f"No such command '{command}'" in result.output


@pytest.fixture
def cloud(monkeypatch):
    from mobilerun.clients.cloud.transport import client as connection

    sdk = SimpleNamespace(tasks=SimpleNamespace())

    @asynccontextmanager
    async def client(api_key, base_url, **kwargs):
        yield sdk

    # cloud_client itself is a synchronous factory returning an async context manager.
    monkeypatch.setattr(connection, "cloud_client", client)
    return sdk.tasks


def test_trajectory_json_and_download(cloud, monkeypatch, tmp_path):
    import httpx

    async def trajectory(task_id):
        assert task_id == "abc"
        return TaskGetTrajectoryResponse.model_validate(
            {
                "trajectory": [
                    {
                        "event": "ScreenshotEvent",
                        "data": {"index": 4, "url": "https://example.test/shot"},
                    }
                ]
            }
        )

    cloud.get_trajectory = trajectory

    class HTTP:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, url):
            assert url == "https://example.test/shot"
            return SimpleNamespace(content=b"image", raise_for_status=lambda: None)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: HTTP())
    result = CliRunner().invoke(
        agent, ["task", "trajectory", "abc", "--out", str(tmp_path), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["trajectory"][0]["event"] == "ScreenshotEvent"
    assert (tmp_path / "screenshot-4.png").read_bytes() == b"image"


def test_trajectory_prompts_for_missing_task_id(cloud, monkeypatch):
    from mobilerun.cli.base import menu

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", lambda label: "prompted-id")

    async def trajectory(task_id):
        assert task_id == "prompted-id"
        return TaskGetTrajectoryResponse.model_validate({"trajectory": []})

    cloud.get_trajectory = trajectory
    result = CliRunner().invoke(agent, ["task", "trajectory", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"trajectory": []}


def test_not_logged_in(monkeypatch):
    from mobilerun.clients.cloud.transport import client as connection
    from mobilerun.errors.cloud import CloudAuthRequired

    def missing(*args, **kwargs):
        raise CloudAuthRequired(code="credentials_required")

    monkeypatch.setattr(connection, "cloud_client", missing)
    result = CliRunner().invoke(agent, ["task", "trajectory", "abc"])
    assert result.exit_code != 0 and "Not logged in" in result.output
    assert "mobilerun account login" in result.output


def test_not_found(cloud):
    import httpx
    from mobilerun_sdk import NotFoundError

    async def missing(task_id):
        response = httpx.Response(404, request=httpx.Request("GET", "https://example.test"))
        raise NotFoundError("private server response", response=response, body=None)

    cloud.get_trajectory = missing
    result = CliRunner().invoke(agent, ["task", "trajectory", "abc"])
    assert result.exit_code != 0 and "Task not found: abc" in result.output
    assert "private server response" not in result.output


def test_trajectory_without_out_does_not_download(cloud, monkeypatch):
    import httpx

    async def trajectory(task_id):
        return TaskGetTrajectoryResponse.model_validate({"trajectory": []})

    cloud.get_trajectory = trajectory

    def no_http(**kwargs):
        raise AssertionError("unexpected screenshot download")

    monkeypatch.setattr(httpx, "AsyncClient", no_http)
    result = CliRunner().invoke(agent, ["task", "trajectory", "abc"])
    assert result.exit_code == 0 and '"trajectory": []' in result.output


def test_trajectory_does_not_supply_billing(monkeypatch):
    from mobilerun.clients.cloud.resources.tasks import Tasks

    calls = []

    async def trajectory(self, *args, **kwargs):
        calls.append((args, kwargs))
        return TaskGetTrajectoryResponse.model_validate({"trajectory": []})

    monkeypatch.setattr(Tasks, "trajectory", trajectory)
    result = CliRunner().invoke(agent, ["task", "trajectory", "abc"])
    assert result.exit_code == 0, result.output
    assert calls == [(("abc",), {})]
