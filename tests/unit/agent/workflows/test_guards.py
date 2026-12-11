import re
from itertools import pairwise
from typing import Literal

import pytest
from mobilerun.models.recording import Fingerprint
from mobilerun_core import Action

from mobilerun_agents.agent.memory.blocks.history import HistoryBlock
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.progress.guard import check
from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
from mobilerun_agents.agent.workflows.core.state import ActionRecord, AgentState
from mobilerun_agents.config.user_config import AgentConfig, MobileConfig
from tests.unit.screen_fixtures import screen_view


@pytest.mark.parametrize(
    ("screens", "names", "max_steps", "reason", "message"),
    [
        ("AB", "a", 1, "max_steps", "Stopped: reached the step limit (1)."),
        ("AAAAA", "aaaa", 25, None, None),
        ("AAAAAA", "abcde", 25, "stuck", "Stopped: screen unchanged for 5 steps."),
        ("AAAAA", "abcd", 25, None, None),
        ("ABABABA", "abcdef", 25, None, None),
        ("ABABABAB", "abcdefg", 25, "cycle", "Stopped: visited the same screen 4 times."),
        ("ABABABABA", "abcdefgh", 25, "cycle", "Stopped: visited the same screen 4 times."),
        ("ABABABACA", "abcdefgh", 25, None, None),
    ],
)
def test_guards(screens, names, max_steps, reason, message):
    snapshots = [
        StepSnapshot(
            ui=screen_view(), fingerprint=Fingerprint(app=None, activity=None, elements=(screen,))
        )
        for screen in screens
    ]
    state = AgentState(goal="Find the screen", max_steps=max_steps, current=snapshots[-1])
    for step, (before, after), name in zip(
        range(1, len(screens)), pairwise(snapshots), names, strict=True
    ):
        state.actions.append(
            ActionRecord(
                step=step,
                action=Action(name, {}, "tool"),
                call_id=str(step),
                ok=True,
                summary="done",
                thought=None,
                before=before,
                screen_changed=before.fingerprint != after.fingerprint,
            )
        )
    stopped = check(state, AgentConfig())
    assert (stopped.reason if stopped else None) == reason
    assert (stopped.message if stopped else None) == message


@pytest.mark.anyio
async def test_scrolling_new_text_on_same_structure_is_progress():
    def snapshot(page):
        return StepSnapshot(
            ui=screen_view(formatted_text=page),
            fingerprint=Fingerprint(app="shop", activity=None, elements=("row",)),
        )

    first = snapshot("Page 0")
    state = AgentState(current=first)
    for step in range(1, 6):
        before, after = state.current, snapshot(f"Page {step}")
        assert before.fingerprint == after.fingerprint == first.fingerprint
        state.actions.append(
            ActionRecord(
                step=step,
                before=before,
                ok=True,
                summary="scroll",
                action=Action("swipe", {}, "tool"),
                call_id=str(step),
                screen_changed=before.compare(after),
            )
        )
        state.current = after
    assert all(action.screen_changed is True for action in state.actions)
    assert check(state, AgentConfig(no_progress_fail_after=5)) is None


@pytest.mark.anyio
@pytest.mark.parametrize("variation", ["same", "index", "target", "argument", "tool"])
async def test_zip_sheet_repeat_ignores_carousel_changes(variation):
    state = AgentState(max_steps=25)
    config = AgentConfig()
    warning = 'tap_element on TextView "Enter a US zip code" repeated 3×'

    def snapshot(n):
        return StepSnapshot(
            ui=screen_view(
                elements=(
                    {"index": 0, "resourceId": f"carousel-frame-{n}"},
                    {
                        "index": 26 + n if variation == "index" else 26,
                        "className": "android.widget.TextView",
                        "text": (
                            "Search" if variation == "target" and n % 2 else "Enter a US zip code"
                        ),
                    },
                ),
            ),
            fingerprint=Fingerprint(app=None, activity=None, elements=(f"carousel-frame-{n}",)),
        )

    for step in range(1, 6):
        before, after = snapshot(step), snapshot(step + 1)
        args = {"index": 26 + step if variation == "index" else 26}
        if variation == "argument":
            args["duration_ms"] = 200 + step % 2
        state.actions.append(
            ActionRecord(
                step=step,
                action=Action(
                    "long_press_element" if variation == "tool" and step % 2 else "tap_element",
                    args,
                    "tool",
                ),
                call_id=str(step),
                ok=True,
                summary="done",
                before=before,
                screen_changed=before.compare(after),
            )
        )
        state.current = after
        assert state.actions[-1].screen_changed is True
        hints = await HistoryBlock(config=config).render(state)
        if variation in {"same", "index"} and step >= 3:
            assert (
                warning.replace("3×", f"{step}×")
                + " — it isn't working; try a different element or action"
                in hints
            )
        else:
            assert "repeated" not in hints
        stopped = check(state, config)
        if step == 5 and variation in {"same", "index"}:
            assert stopped is not None and stopped.reason == "stuck"
            assert stopped.message == "Stopped: repeated the same action 5 times."
        else:
            assert stopped is None


def test_target_uses_before_snapshot_not_element_index():
    from mobilerun_agents.agent.workflows.core.utils.targets.labels import target

    for index in (26, 41):
        record = ActionRecord(
            step=1,
            action=Action("tap_element", {"index": index}, "tool"),
            call_id="tap",
            ok=True,
            summary="done",
            before=StepSnapshot(
                ui=screen_view(
                    elements=(
                        {
                            "index": index,
                            "className": "android.widget.TextView",
                            "text": "Enter a US zip code",
                        },
                    ),
                )
            ),
        )
        assert target(record) == 'TextView "Enter a US zip code"'


def _history(screens: str, calls_per_step: tuple[int, ...]) -> AgentState:
    snapshots = [
        StepSnapshot(
            ui=screen_view(),
            fingerprint=(
                Fingerprint(app=None, activity=None, elements=(screen,)) if screen != "?" else None
            ),
        )
        for screen in screens
    ]
    return AgentState(
        current=snapshots[-1],
        max_steps=25,
        actions=[
            ActionRecord(
                step=step,
                action=Action("tap", {"x": step}, "tool"),
                call_id=f"{step}-{call}",
                ok=True,
                summary="done",
                before=before,
                screen_changed=before.compare(after),
            )
            for step, ((before, after), calls) in enumerate(
                zip(pairwise(snapshots), calls_per_step, strict=True), start=1
            )
            for call in range(calls)
        ],
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("screens", "calls_per_step", "reason", "expected"),
    [
        ("AA", (3,), "stuck", 1),
        ("AAAA", (3, 1, 2), "stuck", 3),
        ("ABAA", (1, 1, 2), "stuck", 1),
        ("AA?AA", (2, 1, 1, 2), "stuck", 1),
        ("AA?", (1, 2), "stuck", 0),
        ("ABABA", (3, 2, 1, 3), "cycle", 2),
        ("ABABA?BA", (2, 1, 1, 2, 1, 2, 1), "cycle", 1),
        ("ABA?ABABA", (1,) * 8, "cycle", 3),
        ("ABABACA", (1,) * 6, "cycle", 1),
        ("ABABA?", (1,) * 5, "cycle", 0),
    ],
)
async def test_progress_note_and_guard_count_the_same_history(
    screens: str, calls_per_step: tuple[int, ...], reason: Literal["stuck", "cycle"], expected: int
):
    state = _history(screens, calls_per_step)
    common = {"stuck_fail_after": 25}
    if reason == "stuck":
        common.update(no_progress_note_after=1, cycle_note_after=25, cycle_fail_after=25)
        threshold = "no_progress_fail_after"
        pattern = r"screen was unchanged after (\d+) consecutive steps"
    else:
        common.update(cycle_note_after=1, no_progress_note_after=25, no_progress_fail_after=25)
        threshold = "cycle_fail_after"
        pattern = r"been on this screen (\d+) times"

    hints = await HistoryBlock(config=AgentConfig.model_validate(common)).render(state)
    match = re.search(pattern, hints)
    note_count = int(match[1]) if match else 0
    guard_count = max(
        (
            value
            for value in range(1, len(state.actions) + 2)
            if (stopped := check(state, AgentConfig.model_validate({**common, threshold: value})))
            is not None
            and stopped.reason == reason
        ),
        default=0,
    )
    assert note_count == guard_count == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("screens", "calls_per_step", "repeat_target", "note"),
    [
        ("AAAA", (3, 1, 1), False, "unchanged after 3 consecutive steps"),
        ("ABABABA", (2, 1, 2, 1, 1, 1), False, "been on this screen 3 times"),
        ("ABCD", (1, 1, 1), True, "tap on (12, 12) repeated 3×"),
    ],
)
async def test_default_progress_note_precedes_stop(screens, calls_per_step, repeat_target, note):
    state = _history(screens, calls_per_step)
    if repeat_target:
        for record in state.actions:
            record.action = Action("tap", {"x": 12, "y": 12}, "tool")
    config = MobileConfig()
    assert check(state, config.agent) is None
    memory = RunMemory.for_executor(config, "android")
    try:
        (message,) = await memory.aget(state=state)
        assert note in message.content
        assert "<history>" not in message.content
        if screens.startswith("ABA"):
            assert "You were on this screen at step 5. Last action here: tap" in message.content
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_configured_history_and_progress_render_warnings_once():
    config = MobileConfig(memory={"executor": {"blocks": ["history", "progress"]}})
    memory = RunMemory.for_executor(config, "android")
    try:
        (message,) = await memory.aget(state=_history("AAAA", (1, 1, 1)))
        assert "1 · tap" in message.content
        assert message.content.count("unchanged after 3 consecutive steps") == 1
    finally:
        await memory.aclose()
