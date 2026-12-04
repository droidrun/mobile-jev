from llama_index.core.utils import get_tokenizer

from mobilerun_agents.agent.workflows.core.state import PlanningState
from mobilerun_agents.config.prompts import render_prompt

from ..utils.subgoals.status import status_label
from . import StateBlock


class SubgoalHistoryBlock(StateBlock[PlanningState, str]):
    name: str = "subgoal_history"
    priority: int = 1
    history: int

    async def render(self, state: PlanningState) -> str:
        results = state.results[-self.history - 1 : -1]
        if not results:
            return ""
        entries = [
            " ".join(
                f"{status_label(result.status)}: {result.subgoal}{': ' + result.status.message if result.status.message else ''}".split()
            )
            for result in results
        ]
        return render_prompt("assets/prompts/memory/subgoals.jinja2", entries=entries)

    async def atruncate(self, content: str | list[object], tokens_to_truncate: int) -> str:
        if not content:
            return ""
        assert type(content) is str
        if tokens_to_truncate <= 0:
            return content
        tokenize = get_tokenizer()
        limit = len(tokenize(content)) - tokens_to_truncate
        heading, *entries = content.splitlines()
        for index in range(1, len(entries)):
            retained = "\n".join([heading, *entries[index:]])
            if len(tokenize(retained)) <= limit:
                return retained
        return ""
