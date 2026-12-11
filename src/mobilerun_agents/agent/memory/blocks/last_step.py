import json

from llama_index.core.base.llms.types import ContentBlock, TextBlock

from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
from mobilerun_agents.agent.workflows.core.state import AgentState
from mobilerun_agents.agent.workflows.core.utils.targets.elements import element_label
from mobilerun_agents.config.prompts import render_prompt

from . import StateBlock


def _screen(snapshot: StepSnapshot | None) -> dict[str, object]:
    ui = snapshot.ui if snapshot is not None else None
    phone = ui.phone_state if ui is not None else {}
    focus = None
    if ui is not None and ui.focused_index is not None:
        if (row := ui.element(ui.focused_index)) is not None:
            focus = element_label(row, limit=None, focused=True)
    return {
        "package": phone.get("packageName"),
        "activity": phone.get("activityName"),
        "focus": focus or None,
        "keyboard": phone.get("keyboardVisible"),
    }


class LastStepBlock(StateBlock[AgentState, list[ContentBlock]]):
    """Render structured action history; live model images are not history."""

    name: str = "last_step"
    priority: int = 0

    async def render(self, state: AgentState) -> list[ContentBlock]:
        if not state.actions:
            return []
        step = max(record.step for record in state.actions)
        records = [record for record in state.actions if record.step == step]
        first = records[0]
        before = first.before
        text = render_prompt(
            "assets/prompts/memory/last_step.jinja2",
            step=step,
            calls=[
                (
                    record.action.name,
                    json.dumps(dict(record.action.arguments)),
                    record.ok,
                    record.summary,
                )
                for record in records
            ],
            thought=first.thought,
            before=_screen(before),
            after=_screen(state.current),
            screen_changed=first.screen_changed,
        )
        return [TextBlock(text=text)]
