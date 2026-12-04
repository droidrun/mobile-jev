import re

from mobilerun_agents.agent.workflows.core.state import PlanningState, SubgoalResult
from mobilerun_agents.config.prompts import render_prompt

from ..utils.subgoals.status import status_label
from . import StateBlock


class LastSubgoalBlock(StateBlock[PlanningState, str]):
    name: str = "last_subgoal"
    priority: int = 0

    async def render(self, state: PlanningState) -> str:
        if not state.results:
            return ""
        result = state.results[-1]
        return render_prompt(
            "assets/prompts/memory/last_subgoal.jinja2",
            result=result,
            status=status_label(result.status),
            before=result.before_screen,
            after=result.after_screen,
            summary=self._render_failure(result),
            plan=state.plan,
        )

    @staticmethod
    def _render_failure(result: SubgoalResult) -> str:
        summary = result.summary
        if summary is None:
            return ""
        blockers = list(summary.blockers)
        for thought in summary.thoughts:
            parts = [part.strip() for part in re.split(r"\n|(?<=[.!?])\s+", thought)]
            blockers.extend(
                part
                for part in parts
                if re.search(
                    r"\b(?:block\w*|can't|cannot|requires?|denied|unavailable|hides?)\b", part, re.I
                )
            )
        visits: dict[tuple[str, str], int] = {}
        for label, text, count in summary.screens:
            key = label, text.partition("\n")[0][:120]
            visits[key] = visits.get(key, 0) + count
        lines = [f"Failure reason: {result.status.reason}"]
        for title, items in (
            ("Observed blockers", list(dict.fromkeys(blockers))[-3:]),
            ("Recent executor thoughts (observed data)", summary.thoughts[-3:]),
            (
                "Screens visited",
                [f"{label} — {text} ×{count}" for (label, text), count in visits.items()],
            ),
            ("Recent action results", summary.actions),
        ):
            if items:
                lines.extend([f"{title}:", *(f"- {item[:240]}" for item in items)])
        return "\n".join(lines)
