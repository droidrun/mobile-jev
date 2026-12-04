"""Scope the private trace pipeline to an opted-in workflow."""

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from mobilerun.utils.redaction import Redactor
from opentelemetry.context import Context, attach, detach
from opentelemetry.trace import get_current_span

from mobilerun_agents.config.user_config import TracingConfig

from .traces.pipeline import TracePipeline
from .traces.run import RunTrace
from .traces.state import active
from .traces.state import redactor as run_redactor

_log = logging.getLogger(__name__)


@asynccontextmanager
async def trace_run(
    config: TracingConfig, run_id: str, redactor: Redactor | None = None
) -> AsyncIterator[RunTrace]:
    """Enter before scheduling workflow.run(); exit after draining and awaiting its handler."""
    async with AsyncExitStack() as scope:
        token = active.set(False)
        scope.callback(active.reset, token)
        scope.callback(run_redactor.reset, run_redactor.set(redactor))
        run = RunTrace(None)
        if config.enabled:
            try:
                pipeline = TracePipeline.for_config(config)
                if pipeline is not None:
                    from openinference.instrumentation import using_attributes

                    scope.push_async_exit(pipeline.flush_on_exit)
                    active.set(True)
                    scope.callback(detach, attach(Context()))
                    session = config.langfuse_session_id or run_id
                    user = config.langfuse_user_id
                    scope.enter_context(using_attributes(session_id=session, user_id=user))
                    if pipeline.client is not None:
                        from langfuse import propagate_attributes

                        scope.enter_context(
                            pipeline.client.start_as_current_observation(
                                name="agent.run", as_type="agent"
                            )
                        )
                        root = get_current_span()
                        scope.enter_context(propagate_attributes(session_id=session, user_id=user))
                    else:
                        root = scope.enter_context(
                            pipeline.provider.get_tracer("mobilerun.agent").start_as_current_span(
                                "agent.run",
                                attributes={
                                    "openinference.span.kind": "AGENT",
                                    "session.id": session,
                                    "user.id": user,
                                },
                                record_exception=False,
                                set_status_on_exception=False,
                            )
                        )
                    run = RunTrace(root)
            except Exception as error:
                active.set(False)
                _log.warning("Unable to initialize tracing (%s)", type(error).__name__)
        yield run
