"""Easy agent-to-macro demo: an agent checks eBay once, then a plain macro repeats it.

Run `python tests/demo/ebay_macro_demo.py [DEVICE]` (uses model tokens; needs the eBay app).
Without DEVICE it uses the device saved by `mobilerun device set-default`.
"""

from pathlib import Path

import click
from mobilerun.cli.devices.base.device import device_command
from mobilerun.macro import MacroPlayer, load_macro, resolve_macro_path
from mobilerun_core import AsyncDevice

from mobilerun_agents import AgentOperator, LlamaIndexLLMSelector
from mobilerun_agents.agent.action_selector.llm.factory import build_llm

APP = "com.ebay.mobile"
GOAL = (
    "Open the eBay app, search for 'nintendo switch' and tell me the title and price "
    "of the first listing. Don't buy, bid or sign in."
)
PROVIDER, MODEL = "openai", "gpt-6-luna"
MAX_STEPS = 30


async def main(device: AsyncDevice) -> None:
    # 1. The agent does the task. It records every device action and, when it
    #    succeeds, publishes those actions as a macro named after the run.
    agent = AgentOperator(LlamaIndexLLMSelector(await build_llm(PROVIDER, MODEL)))
    result = await agent.do(device, GOAL, max_steps=MAX_STEPS)
    if not result.success or result.trajectory_path is None:
        raise click.ClickException(f"Agent did not finish: {result.answer or '-'}")
    click.echo(f"1. Agent: {result.answer}")

    # 2. The macro: the agent's actions, without the model.
    path = resolve_macro_path(Path(result.trajectory_path).name)
    macro = load_macro(path)
    click.echo(f"2. Macro with {len(macro)} action(s): {path}")

    # 3. Reset the phone so the macro starts where the agent started.
    await device.stop_app(APP)
    await device.key("home")
    click.echo("3. Reset the phone")

    # 4. Replay: same taps and typing, no model calls.
    player = MacroPlayer(device)
    await player.replay_macro(macro)
    click.echo(f"4. Replayed {player.executed_steps} action(s)")


@click.command()
@device_command
async def cli(device: AsyncDevice) -> None:
    """Let an agent check eBay, then replay what it did as a macro."""
    await main(device)


if __name__ == "__main__":
    cli()
