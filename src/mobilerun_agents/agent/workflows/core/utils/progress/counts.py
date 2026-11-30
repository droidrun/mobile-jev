from collections.abc import Sequence
from itertools import groupby, takewhile
from typing import Any

from mobilerun.models.recording import Fingerprint

from ...state import ActionRecord
from ..targets.action import ActionTarget


def repeated_target(actions: Sequence[ActionRecord]) -> int:
    """Count the consecutive calls matching the last action's name, target and other args."""
    if not actions:
        return 0

    def key(record: ActionRecord) -> tuple[str, tuple[object, ...], dict[str, Any]] | None:
        action = record.action
        resolved = ActionTarget.resolve(action.name, action.arguments, record.before.ui)
        if resolved is None:
            return None
        args = {k: v for k, v in action.arguments.items() if k not in resolved.fields}
        return action.name, resolved.identity(), args

    last = key(actions[-1])
    if last is None:
        return 0
    count = 1
    for i in range(len(actions) - 2, -1, -1):
        if key(actions[i]) != last:
            break
        count += 1
    return count


def unchanged_steps(actions: Sequence[ActionRecord]) -> int:
    """Count distinct steps in the trailing unchanged action records."""
    unchanged = takewhile(lambda record: record.screen_changed is False, reversed(actions))
    return len({record.step for record in unchanged})


def cycle_visits(actions: Sequence[ActionRecord], current: Fingerprint | None) -> int:
    """Count visits to the current screen since the last unknown or newly seen screen."""
    if current is None:
        return 0
    history = [record.before.fingerprint for record in actions] + [current]
    previous_screens: set[Fingerprint] = set()
    visits = 0
    for screen, _ in groupby(history):
        if screen is None:
            visits = 0
            continue
        if screen not in previous_screens:
            previous_screens.add(screen)
            visits = 0
        if screen == current:
            visits += 1
    return visits
