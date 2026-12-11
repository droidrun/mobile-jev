"""Reuse base replay's device selection, credentials, limits and dry-run mode."""

from collections.abc import Sequence
from typing import Unpack

import click
from mobilerun.core.extensions import Extension
from mobilerun.macro.cli.replay import ReplayOptions, replay_options, run_replay

from mobilerun_agents.agent.approval import IndexedTapApproval
from mobilerun_agents.cli.agent.configuration import load_config
from mobilerun_agents.config.user_config import LLMProfile
from mobilerun_agents.macro_agent import MacroAgentOperator

# Mobilerun's loader checks this plugin API version.
PLUGIN_API_VERSION = 1


@click.command()
@click.option("--provider", help="LLM provider for recovery.")
@click.option("--model", help="LLM model for recovery.")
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
    help="Replace password fields and vault values in recorded UI tree text, descriptions and hints "
    'with "***" '
    "and black out their screenshot areas. Otherwise secrets may be stored.",
)
@replay_options
def replay(
    provider: str | None,
    model: str | None,
    mask: bool,
    mask_recording: bool,
    **options: Unpack[ReplayOptions],
) -> None:
    """Replay a macro by name, folder, or version. Repair needs a recorded after fingerprint."""
    replay_handoff(provider, model, mask=mask, mask_recording=mask_recording, **options)


def replay_handoff(
    provider: str | None,
    model: str | None,
    *,
    extensions: Sequence[Extension] = (),
    mask: bool = False,
    mask_recording: bool = False,
    **options: Unpack[ReplayOptions],
) -> None:
    """Replay with repair; forward explicit SMS consent (`yes`) to base replay."""
    if bool(provider) != bool(model):
        raise click.UsageError("Provide both --provider and --model, or neither")
    if options["dry_run"]:
        run_replay(MacroAgentOperator, extensions=extensions, **options)
        return
    config = load_config()
    if provider and model:
        config = config.model_copy(deep=True)
        config.default_setup = None
        config.setups = {}
        config.profiles = {"recovery": LLMProfile(provider=provider, model=model)}
    approval = IndexedTapApproval()
    run_replay(
        MacroAgentOperator,
        config=config,
        extensions=extensions,
        hitl_gate=approval,
        indexed_tap_approval=approval,
        mask_screens=mask or config.agent.mask_screens,
        mask_recordings=mask_recording or config.recording.mask_recordings,
        **options,
    )
