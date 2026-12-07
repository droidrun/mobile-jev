from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, cast

from llama_index.core.base.llms.types import TextBlock
from llama_index.core.memory import StaticMemoryBlock

from mobilerun_agents.config.paths import resolve_prompt_path
from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import Section

from ...blocks.app_cards import AppCardBlock
from ...blocks.goal import GoalBlock
from ...blocks.history import HistoryBlock
from ...blocks.last_step import LastStepBlock
from ...blocks.last_subgoal import LastSubgoalBlock
from ...blocks.notes import NotesBlock
from ...blocks.progress import ProgressBlock
from ...blocks.subgoals import SubgoalHistoryBlock
from ...blocks.unavailable import UnavailableBlock
from ...models import AgentRole, BlockContext, BlockFactory
from ...options import HistoryOptions, LastStepOptions, SubgoalHistoryOptions


def _require_agent(name: str, context: BlockContext, agent: AgentRole) -> None:
    if context.agent != agent:
        raise ValueError(
            f"Memory block {name!r} is only available to the {agent}, not the {context.agent}"
        )


def _setup(context: BlockContext) -> StaticMemoryBlock:
    Section.model_validate(context.options)
    if context.agent == "executor":
        text = render_prompt("assets/prompts/memory/setup_executor.jinja2")
    else:
        if context.state is None:
            raise ValueError("Planner memory block 'setup' requires the planning setup state")
        text = render_prompt(
            "assets/prompts/memory/setup_planner.jinja2", executor=context.state.executor
        )
    return StaticMemoryBlock(name="setup", static_content=[TextBlock(text=text)], priority=0)


def _goal(context: BlockContext) -> GoalBlock:
    Section.model_validate(context.options)
    return GoalBlock(include_notes="notes" not in context.role_config.blocks)


def _last_step(context: BlockContext) -> LastStepBlock:
    _require_agent("last_step", context, "executor")
    if LastStepOptions.model_validate(context.options).screenshot:
        raise ValueError(
            "memory.executor.options.last_step.screenshot no longer supports true; "
            "remove the setting or set it to false. Use vision: on in the model profile "
            "to include the current screen instead."
        )
    return LastStepBlock()


def _history(context: BlockContext) -> HistoryBlock:
    _require_agent("history", context, "executor")
    options = HistoryOptions.model_validate(context.options)
    return HistoryBlock(
        steps=options.steps,
        config=context.config.agent,
        include_progress="progress" not in context.role_config.blocks,
    )


def _progress(context: BlockContext) -> ProgressBlock:
    _require_agent("progress", context, "executor")
    Section.model_validate(context.options)
    return ProgressBlock(config=context.config.agent)


def _app_cards(context: BlockContext) -> AppCardBlock | UnavailableBlock:
    _require_agent("app_cards", context, "executor")
    Section.model_validate(context.options)
    if context.platform not in ("android", "ios"):
        return UnavailableBlock(name="app_cards", static_content=[])
    return AppCardBlock(
        platform=cast(Literal["android", "ios"], context.platform),
        cards_dir=resolve_prompt_path("assets/app_cards"),
    )


def _notes(context: BlockContext) -> NotesBlock:
    Section.model_validate(context.options)
    return NotesBlock()


def _last_subgoal(context: BlockContext) -> LastSubgoalBlock:
    _require_agent("last_subgoal", context, "planner")
    Section.model_validate(context.options)
    return LastSubgoalBlock()


def _subgoal_history(context: BlockContext) -> SubgoalHistoryBlock:
    _require_agent("subgoal_history", context, "planner")
    options = SubgoalHistoryOptions.model_validate(context.options)
    return SubgoalHistoryBlock(history=options.subgoals)


BUILTIN: Mapping[str, BlockFactory] = MappingProxyType(
    {
        "setup": _setup,
        "goal": _goal,
        "last_step": _last_step,
        "progress": _progress,
        "history": _history,
        "app_cards": _app_cards,
        "notes": _notes,
        "last_subgoal": _last_subgoal,
        "subgoal_history": _subgoal_history,
    }
)
