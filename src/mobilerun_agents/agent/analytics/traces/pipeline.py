from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from threading import Lock
from types import TracebackType
from typing import TYPE_CHECKING, ClassVar

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from pydantic import SecretStr

from mobilerun_agents.config.settings import (
    DEFAULT_LANGFUSE_BASE_URL,
    get_agent_secrets,
    get_agent_settings,
)
from mobilerun_agents.config.user_config import TracingConfig

from .processor import PrivateSpanProcessor
from .sampler import RunSampler

if TYPE_CHECKING:
    from langfuse import Langfuse

_log = logging.getLogger(__name__)


@dataclass
class TracePipeline:
    destination: tuple[str | SecretStr, ...]
    provider: TracerProvider
    client: Langfuse | None

    _instance: ClassVar[TracePipeline | None] = None
    _lock: ClassVar[Lock] = Lock()

    async def flush_on_exit(
        self,
        _typ: type[BaseException] | None,
        error: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        match error:
            case asyncio.CancelledError() | KeyboardInterrupt():
                # A default-executor worker would keep asyncio.run() open during shutdown.
                return
        timeout = get_agent_settings().MOBILERUN_FINALIZE_TELEMETRY_SECONDS
        try:
            if self.client is not None:
                await asyncio.wait_for(asyncio.to_thread(self.client.flush), timeout)
            else:
                await asyncio.wait_for(
                    asyncio.to_thread(self.provider.force_flush, int(timeout * 1000)), timeout
                )
        except Exception:
            _log.warning("Unable to flush traces before deadline")

    @staticmethod
    def _phoenix_processor(endpoint: str) -> SpanProcessor:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        return BatchSpanProcessor(OTLPSpanExporter(endpoint.rstrip("/") + "/v1/traces"))

    @classmethod
    def for_config(cls, config: TracingConfig) -> TracePipeline | None:
        from openinference.instrumentation import TraceConfig
        from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

        settings = get_agent_settings()
        backend = config.provider.lower()
        resource = Resource({})
        destination: tuple[str | SecretStr, ...]
        if backend == "phoenix":
            destination = (backend, settings.PHOENIX_URL, settings.PHOENIX_PROJECT_NAME)
            if settings.PHOENIX_PROJECT_NAME:
                resource = Resource({"openinference.project.name": settings.PHOENIX_PROJECT_NAME})
        elif backend == "langfuse":
            secrets = get_agent_secrets()
            key = config.langfuse_public_key or secrets.LANGFUSE_PUBLIC_KEY
            secret = config.langfuse_secret_key or secrets.LANGFUSE_SECRET_KEY
            if not key or not secret:
                _log.warning("Langfuse credentials missing; skipping trace")
                return None
            url = config.langfuse_host or settings.langfuse_url or DEFAULT_LANGFUSE_BASE_URL
            destination = (backend, url, key)
        else:
            _log.warning("Unknown tracing provider; skipping trace")
            return None
        with cls._lock:
            if cls._instance is not None and cls._instance.destination == destination:
                return cls._instance
            instrumentor = LlamaIndexInstrumentor()
            if instrumentor.is_instrumented_by_opentelemetry or cls._instance is not None:
                _log.warning(
                    "LlamaIndex already instrumented for a different destination; skipping trace"
                )
                return None
            provider = TracerProvider(
                sampler=RunSampler(),
                resource=resource,
                # The OTel superclass constructor has no return annotation.
                active_span_processor=PrivateSpanProcessor(),  # type: ignore[no-untyped-call]
            )
            client = None
            if backend == "langfuse":
                from langfuse import Langfuse

                assert key is not None and secret is not None
                client = Langfuse(
                    public_key=key.get_secret_value(),
                    secret_key=secret.get_secret_value(),
                    base_url=url,
                    tracer_provider=provider,
                )
            else:
                provider.add_span_processor(cls._phoenix_processor(settings.PHOENIX_URL))
            instrumentor.instrument(
                tracer_provider=provider,
                config=TraceConfig(
                    hide_inputs=True,
                    hide_outputs=True,
                    hide_input_messages=True,
                    hide_output_messages=True,
                    hide_input_images=True,
                    hide_llm_invocation_parameters=True,
                ),
            )
            cls._instance = cls(destination, provider, client)
            return cls._instance
