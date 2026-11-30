from pydantic import ValidationError


def profile_validation_message(error: ValidationError) -> str | None:
    """Render profile policy errors without any rejected values."""
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        if item["type"] == "profile_credentials":
            return item["msg"]
        if item["type"] == "profile_provider":
            path = item["loc"]
            profile = f" in profile {path[1]!r}" if len(path) > 2 and path[0] == "profiles" else ""
            return f"Unknown provider{profile}; see `mobilerun agent profiles add --help`."
    return None
