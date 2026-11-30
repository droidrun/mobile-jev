"""Run the selected workflow on a device."""

import click
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.prompts.pickers import require_text
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun_agents.agent.action_selector.loader import build_setup
from mobilerun_agents.agent.auth import CredentialMissing
from mobilerun_agents.agent.logs import configure_cli_logging
from mobilerun_agents.agent.operators import AgentOperator, PlanningOperator
from mobilerun_agents.cli.agent.configuration import VISION_MODES, load_config
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import Vision
from mobilerun_agents.errors import UnknownModel


@click.command()
@click.argument("goal", required=False)
@click.option(
    "--agent-config", type=click.Path(exists=True, dir_okay=False), help="Agent settings file."
)
@click.option("--setup", help="Use this named setup instead of the default.")
@click.option("--steps", type=click.IntRange(min=1))
@click.option("--no-record", is_flag=True, help="Do not save a recording for this run.")
@click.option(
    "--vision",
    type=click.Choice(VISION_MODES),
    help="Override selector vision for this run.",
)
@device_command
async def run(
    goal: str | None,
    agent_config: str | None,
    setup: str | None,
    steps: int | None,
    no_record: bool,
    vision: Vision | None,
    device: AsyncDevice,
) -> None:
    """Run GOAL on a mobile device."""
    configure_cli_logging(debug=bool(click.get_current_context().find_root().params.get("debug")))
    try:
        goal = await require_text(goal, "goal")
        config = load_config(agent_config)
        with ConfigLoader.override(config):
            try:
                spec = await build_setup(setup, vision)
                record = False if no_record else None
                operator = (
                    PlanningOperator(planner=spec.planner, executor=spec.executor, record=record)
                    if spec.planner is not None
                    else AgentOperator(selector=spec.selector, record=record)
                )
            except (CredentialMissing, UnknownModel, ValueError) as exc:
                raise click.ClickException(str(exc)) from None
            result: ExecutionResult[BaseModel] = await operator.do(device, goal, max_steps=steps)
    except KeyboardInterrupt:
        raise click.exceptions.Exit(130) from None
    if not result.success:
        raise click.exceptions.Exit(1)
