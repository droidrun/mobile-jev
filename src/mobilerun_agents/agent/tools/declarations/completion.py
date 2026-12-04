from ..models.results import Completion
from .decorator import tool


@tool
async def complete(
    success: bool, message: str | None, output: dict[str, object] | None = None
) -> Completion:
    """Mark the task as complete."""
    return Completion(success, message, output)
