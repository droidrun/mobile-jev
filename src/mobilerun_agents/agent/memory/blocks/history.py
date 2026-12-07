import json

from llama_index.core.utils import get_tokenizer
from pydantic import Field

from mobilerun_agents.agent.workflows.core.state import ActionRecord, AgentState
from mobilerun_agents.agent.workflows.core.utils.targets.labels import target
from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import AgentConfig

from ..utils.rendering.progress import SCREEN_CHANGE, render_progress
from . import StateBlock


class HistoryBlock(StateBlock[AgentState, str]):
    name: str = "history"
    priority: int = 2
    steps: int = 5
    include_progress: bool = True
    config: AgentConfig = Field(default_factory=AgentConfig)

    async def render(self, state: AgentState) -> str:
        if not state.actions:
            return ""
        by_step: dict[int, list[ActionRecord]] = {}
        for record in state.actions:
            by_step.setdefault(record.step, []).append(record)
        steps = [
            (
                step,
                [_action(record) for record in by_step[step]],
                SCREEN_CHANGE[by_step[step][0].screen_changed],
            )
            for step in sorted(by_step)[-self.steps - 1 : -1]
        ]
        return render_prompt(
            "assets/prompts/memory/history.jinja2",
            steps=steps,
            progress=render_progress(state, self.config) if self.include_progress else "",
        )

    async def atruncate(self, content: str | list[object], tokens_to_truncate: int) -> str:
        if not content:
            return ""
        # Upstream supplies [] if the block was absent from the rendered content.
        assert type(content) is str
        tokenize = get_tokenizer()
        lines = content.splitlines()
        budget = len(tokenize(content)) - tokens_to_truncate
        for start in range(len(lines)):
            remaining = "\n".join(lines[start:])
            if len(tokenize(remaining)) <= budget:
                return remaining
        return ""


def _action(record: ActionRecord) -> str:
    index = record.action.arguments.get("index")
    indexed = f" [{index}]" if type(index) is int else ""
    args = {
        key: value
        for key, value in record.action.arguments.items()
        if key != "index" or not indexed
    }
    parameters = json.dumps(args, separators=(",", ":")) if args else ""
    label = target(record, limit=None)
    status = "✓" if record.ok else "✗"
    summary = " ".join(record.summary[:120].split())
    return (
        f"{record.action.name}{indexed}{' ' + parameters if parameters else ''}"
        f"{' ' + label if label else ''} {status}{': ' + summary if summary else ''}"
    )
