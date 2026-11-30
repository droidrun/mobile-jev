"""Resolve agent assets and absolute prompt overrides."""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parents[1]


def legacy_prompt_reference(value: str) -> str | None:
    """Freeze a legacy CWD override or rewrite a bundled prompt for agents.yaml."""
    try:
        path = Path(value).expanduser()
    except RuntimeError:
        return None  # A legacy path may refer to a user who no longer exists.
    if path.is_absolute():
        return value
    if path.parts[:2] == ("assets", "prompts") and ".." not in path.parts:
        if (_PACKAGE_DIR / path).is_file():
            return path.as_posix()
    if path.is_file():
        return str(path.resolve())
    if path.parts[:2] == ("config", "prompts") and ".." not in path.parts:
        asset = Path("assets", *path.parts[1:])
        if (_PACKAGE_DIR / asset).is_file():
            return asset.as_posix()
    return None


def resolve_prompt_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        resolved = path.resolve()
        if resolved.exists():
            return resolved
        raise FileNotFoundError(f"Prompt path not found: {resolved}")
    candidate = (_PACKAGE_DIR / path).resolve()
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Prompt not found in package: {candidate}")
