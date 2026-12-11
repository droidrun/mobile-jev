"""Run the selected workflow on a device."""

import click
from mobilerun.cli.base import menu, prompts
from mobilerun.cli.devices.base.device import device_command
from mobilerun.core.operator import load_operator
from mobilerun.core.runs import recording_scope
from mobilerun.errors import PluginAPIVersionError
from mobilerun.errors.operator_plugins import OperatorPluginError
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun_agents.agent.action_selector.loader import build_setup
from mobilerun_agents.agent.auth import CredentialMissing
from mobilerun_agents.agent.logs import configure_cli_logging
from mobilerun_agents.agent.operators.agent import AgentOperator
from mobilerun_agents.agent.operators.planning import PlanningOperator
from mobilerun_agents.cli.agent.configuration import VISION_MODES, load_config
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import Vision
from mobilerun_agents.errors import UnknownModel


class _RunCommand(click.Command):
    def invoke(self, ctx: click.Context) -> object:
        if ctx.params.get("operator_name") is not None and (
            ctx.params.get("setup") is not None
            or ctx.params.get("vision") is not None
            or any(ctx.params.get(flag) for flag in ("mask", "mask_recording", "full_evidence"))
        ):
            raise click.UsageError(
                "--operator cannot be combined with --setup, --vision, --mask, "
                "--mask-recording, or --full-evidence."
            )
        return super().invoke(ctx)


@click.command(cls=_RunCommand)
@click.argument("goal", required=False)
@click.option(
    "--agent-config", type=click.Path(exists=True, dir_okay=False), help="Agent settings file."
)
@click.option("--setup", help="Use this named setup instead of the default.")
@click.option("--operator", "operator_name", help="Use an installed operator plugin by name.")
@click.option("--steps", type=click.IntRange(min=1))
@click.option("--no-record", is_flag=True, help="Do not save a recording for this run.")
@click.option(
    "--full-evidence", is_flag=True, help="Also record before/after UI trees and screenshots."
)
@click.option(
    "--mask",
    is_flag=True,
    help="Replace password fields and vault values in agent UI tree text, descriptions and hints "
    'with "***" '
    "and black out their screenshot areas. Otherwise secrets may be sent to the LLM.",
)
@click.option(
    "--mask-recording",
    is_flag=True,
    help="With --full-evidence, replace password fields and vault values in recorded UI tree text, descriptions and hints "
    'with "***" and black out their screenshot areas. Otherwise secrets may be stored.',
)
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
    operator_name: str | None,
    steps: int | None,
    no_record: bool,
    full_evidence: bool,
    mask: bool,
    mask_recording: bool,
    vision: Vision | None,
    device: AsyncDevice,
) -> None:
    """Run GOAL on a mobile device."""
    configure_cli_logging(debug=bool(click.get_current_context().find_root().params.get("debug")))
    try:
        if goal is None:
            if not menu.is_interactive():
                raise click.UsageError("Missing argument 'GOAL'.")
            goal = (await prompts.text_prompt_async("goal")).strip()
            if not goal:
                raise click.exceptions.Exit(0)
        config = load_config(agent_config)
        if operator_name and (config.agent.mask_screens or config.recording.mask_recordings):
            raise click.UsageError(
                "--operator cannot be combined with --setup, --vision, --mask, "
                "--mask-recording, or --full-evidence (including configured masking)."
            )
        with ConfigLoader.override(config), recording_scope(enabled=not no_record):
            try:
                if operator_name:
                    factory = load_operator(operator_name)
                    try:
                        operator = factory(extensions=())
                    except TypeError as exc:
                        raise click.ClickException(
                            f"Operator '{operator_name}' could not be constructed: {exc}"
                        ) from None
                else:
                    spec = await build_setup(setup, vision)
                    mask_screens = mask or config.agent.mask_screens
                    mask_recordings = mask_recording or config.recording.mask_recordings
                    operator = (
                        PlanningOperator(
                            planner=spec.planner,
                            executor=spec.executor,
                            full_evidence=full_evidence,
                            mask_screens=mask_screens,
                            mask_recordings=mask_recordings,
                        )
                        if spec.planner is not None
                        else AgentOperator(
                            selector=spec.selector,
                            full_evidence=full_evidence,
                            mask_screens=mask_screens,
                            mask_recordings=mask_recordings,
                        )
                    )
            except (
                CredentialMissing,
                UnknownModel,
                OperatorPluginError,
                PluginAPIVersionError,
                ValueError,
            ) as exc:
                raise click.ClickException(str(exc)) from None
            result: ExecutionResult[BaseModel] = await operator.do(device, goal, max_steps=steps)
    except KeyboardInterrupt:
        raise click.exceptions.Exit(130) from None
    if not result.success:
        raise click.exceptions.Exit(1)
