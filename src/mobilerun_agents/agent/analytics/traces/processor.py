from opentelemetry.sdk.trace import Event, ReadableSpan, SynchronousMultiSpanProcessor
from opentelemetry.trace import Status


class PrivateSpanProcessor(SynchronousMultiSpanProcessor):
    """Omit exception messages and status descriptions before sending finished spans."""

    def on_end(self, span: ReadableSpan) -> None:
        if span.status.description or any(event.name == "exception" for event in span.events):
            events = [
                Event(
                    event.name,
                    (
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
                name=span.name,
                context=span.get_span_context(),
                parent=span.parent,
                resource=span.resource,
                attributes=span.attributes,
                events=events,
                links=span.links,
                kind=span.kind,
                status=Status(span.status.status_code),
                start_time=span.start_time,
                end_time=span.end_time,
                instrumentation_scope=span.instrumentation_scope,
            )
        super().on_end(span)
