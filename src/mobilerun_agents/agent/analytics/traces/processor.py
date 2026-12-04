from collections.abc import Sequence

from opentelemetry.sdk.trace import Event, ReadableSpan, SynchronousMultiSpanProcessor
from opentelemetry.trace import Link, Status
from opentelemetry.util.types import Attributes, AttributeValue

from .state import redactor as run_redactor


class PrivateSpanProcessor(SynchronousMultiSpanProcessor):
    """Strip exception text and mask run values before sending finished spans."""

    def on_end(self, span: ReadableSpan) -> None:
        redactor = run_redactor.get()

        def safe(text: str) -> str:
            return redactor.redact(text) if redactor is not None else text

        def attributes(values: Attributes) -> dict[str, AttributeValue]:
            result: dict[str, AttributeValue] = {}
            for key, value in (values or {}).items():
                if isinstance(value, str):
                    value = safe(value)
                elif isinstance(value, Sequence) and all(isinstance(item, str) for item in value):
                    value = tuple(safe(str(item)) for item in value)
                elif safe(str(value)) != str(value):
                    value = "***"
                result[safe(key)] = value
            return result

        if (
            redactor is not None
            or span.status.description
            or any(event.name == "exception" for event in span.events)
        ):
            events = [
                Event(
                    safe(event.name),
                    attributes(
                        event.attributes
                        if event.name != "exception"
                        else {
                            key: value
                            for key, value in (event.attributes or {}).items()
                            if key == "exception.type"
                        }
                    ),
                    event.timestamp,
                )
                for event in span.events
            ]
            span = ReadableSpan(
                name=safe(span.name),
                context=span.get_span_context(),
                parent=span.parent,
                resource=span.resource,
                attributes=attributes(span.attributes),
                events=events,
                links=[Link(link.context, attributes(link.attributes)) for link in span.links],
                kind=span.kind,
                status=Status(span.status.status_code),
                start_time=span.start_time,
                end_time=span.end_time,
                instrumentation_scope=span.instrumentation_scope,
            )
        super().on_end(span)
