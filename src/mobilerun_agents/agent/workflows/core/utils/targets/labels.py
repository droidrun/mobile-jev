from ...state import ActionRecord
from .action import ActionTarget


def target(record: ActionRecord, limit: int | None = 60) -> str | None:
    """Return the shared label, independent of the transient index and screen fingerprint."""
    resolved = ActionTarget.resolve(record.action.name, record.action.arguments, record.before.ui)
    return resolved.label(limit) if resolved is not None else None
