from dataclasses import dataclass, field


@dataclass
class ActionResult:
    """What the agent sees after an action runs."""

    success: bool
    summary: str

    def __str__(self) -> str:
        return self.summary


@dataclass(frozen=True)
class Completion:
    """Unvalidated tool reply; the workflow decides whether to accept it."""

    success: bool
    message: str | None
    output: dict[str, object] | None = field(repr=False)
