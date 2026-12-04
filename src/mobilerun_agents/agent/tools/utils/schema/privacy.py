from typing import Any


def strip_sensitive_constraints(schema: dict[str, Any], parameters: frozenset[str]) -> None:
    definitions = schema.get("$defs", {})
    visited: set[str] = set()

    def scrub(node: Any) -> None:
        match node:
            case dict():
                for key in ("default", "examples", "example", "const", "enum", "pattern"):
                    node.pop(key, None)
                ref = node.get("$ref")
                if type(ref) is str and ref.startswith("#/$defs/"):
                    name = ref.removeprefix("#/$defs/")
                    if name in definitions and name not in visited:
                        visited.add(name)
                        scrub(definitions[name])
                for value in node.values():
                    scrub(value)
            case list():
                for value in node:
                    scrub(value)

    for name in parameters:
        scrub(schema["properties"][name])
