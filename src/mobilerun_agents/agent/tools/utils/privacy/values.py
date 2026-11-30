from collections.abc import Iterator


def sensitive_values(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from sensitive_values(key)
            yield from sensitive_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from sensitive_values(item)
    elif type(value) in (int, float, bool):
        yield str(value)
