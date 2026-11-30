from contextvars import ContextVar

from mobilerun.utils.redaction import Redactor

# OpenInference installs one handler; task-local sampling keeps opted-in runs isolated.
active = ContextVar("agent_tracing_enabled", default=False)
redactor: ContextVar[Redactor | None] = ContextVar("agent_trace_redactor", default=None)
