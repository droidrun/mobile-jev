from contextvars import ContextVar

# OpenInference installs one handler; task-local sampling keeps opted-in runs isolated.
active = ContextVar("agent_tracing_enabled", default=False)
