"""Inspect cloud agent task trajectories after disconnecting."""

import json
from pathlib import Path

import click
import httpx
from mobilerun.cli.base.menu import MenuGroup
from mobilerun.cli.base.run import coro
from mobilerun.clients.cloud.tasks import Tasks
from mobilerun.errors.cloud import CloudAPIError, CloudAuthRequired, CloudResourceNotFound
from mobilerun.models.billing import Billing
from mobilerun_sdk.types.task_get_trajectory_response import TrajectoryTrajectoryScreenshotEvent


@click.group(cls=MenuGroup)
def task() -> None:
    """Inspect cloud agent task trajectories."""


@task.command()
@click.argument("task_id")
@click.option(
    "--out",
    type=click.Path(path_type=Path, file_okay=False),
    help="Save screenshots to DIR.",
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def trajectory(task_id: str, out: Path | None, as_json: bool) -> None:
    """Show TASK_ID's trajectory and optionally download screenshots."""
    try:
        result = await Tasks(billing=Billing.NO_COMMERCE).trajectory(task_id)
    except CloudResourceNotFound:
        raise click.ClickException(f"Task not found: {task_id}") from None
    except CloudAuthRequired:
        raise click.ClickException("Not logged in (run `mobilerun account login`).") from None
    except CloudAPIError as exc:
        raise click.ClickException(str(exc)) from None
    data = result.model_dump(mode="json", exclude_none=True)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(follow_redirects=True) as http:
            for event in result.trajectory:
                if isinstance(event, TrajectoryTrajectoryScreenshotEvent):
                    response = await http.get(event.data.url)
                    response.raise_for_status()
                    (out / f"screenshot-{event.data.index}.png").write_bytes(response.content)
    click.echo(json.dumps(data, indent=None if as_json else 2))
