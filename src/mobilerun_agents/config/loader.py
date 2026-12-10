"""Load agent settings without rewriting the shared device configuration."""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml
from filelock import FileLock
from mobilerun.config.settings import get_settings

from .migration import convert_legacy_config
from .settings import get_agent_settings
from .user_config import MobileConfig, RecordingConfig

_log = logging.getLogger(__name__)
_LEGACY_IMPORTED = "_legacy_imported"
_active_config: ContextVar[MobileConfig | None] = ContextVar("agent_config", default=None)


class _ConfigYAML(yaml.SafeLoader):
    # Keep on/off as strings without changing true/false.
    yaml_implicit_resolvers = {
        initial: [
            (tag, pattern)
            for tag, pattern in rules
            if tag != "tag:yaml.org,2002:bool" or initial in "tTfF"
        ]
        for initial, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }


class ConfigLoader:
    """Resolve and persist the add-on's agent settings."""

    CONFIG_FILE = "agents.yaml"

    @staticmethod
    def get_user_config_dir() -> Path:
        return get_settings().MOBILERUN_USER_CONFIG_DIR

    @classmethod
    def get_user_config_path(cls) -> Path:
        return cls.get_user_config_dir() / cls.CONFIG_FILE

    @staticmethod
    @contextmanager
    def override(config: MobileConfig) -> Iterator[None]:
        token = _active_config.set(config)
        try:
            yield
        finally:
            _active_config.reset(token)

    @classmethod
    def load(cls, config_path: str | None = None) -> MobileConfig:
        if config_path is None and (resolved := _active_config.get()) is not None:
            return resolved
        if config_path:
            config = cls._read_config(Path(config_path))
        else:
            cls._import_legacy()
            try:
                config = cls._read_config(cls.get_user_config_path())
            except FileNotFoundError:
                config = MobileConfig()
        enabled = get_agent_settings().MOBILERUN_AGENT_RECORDING_ENABLED
        if enabled is not None and enabled != config.recording.enabled:
            effective = config.model_copy(update={"recording": RecordingConfig(enabled=enabled)})
            effective._recording_override = (config.recording.enabled, enabled)
            return effective
        return config

    @classmethod
    def update(cls, edit: Callable[[MobileConfig], None]) -> Path:
        """Load, edit and save the persisted settings under one file lock."""
        cls._import_legacy()
        path = cls.get_user_config_path()
        with cls._lock(path.resolve()):
            try:
                config = cls._read_config(path)
            except FileNotFoundError:
                config = MobileConfig()
            edit(config)
            return cls._write_config(config, path)

    @classmethod
    def save(cls, config: MobileConfig) -> Path:
        """Atomically replace the user's agent settings."""
        path = cls.get_user_config_path()
        with cls._lock(path.resolve()):
            return cls._write_config(config, path)

    @staticmethod
    def _lock(path: Path) -> FileLock:
        path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(f"{path}.lock")

    @classmethod
    def _read_config(cls, path: Path) -> MobileConfig:
        data = cls.parse_yaml(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Agent config must be a mapping")
        return cls.from_dict(data)

    @classmethod
    def _import_legacy(cls) -> None:
        destination = cls.get_user_config_path()
        override = get_settings().MOBILERUN_CONFIG
        source = (
            Path(override)
            if override and override.strip()
            else destination.with_name("config.yaml")
        )
        if (
            not source.is_file()
            or source.resolve() == destination.resolve()
            or cls._has_saved_config(destination)
        ):
            return
        with cls._lock(destination.resolve()):
            if cls._has_saved_config(destination):
                return  # Do not replace settings or the marker of an earlier import.
            try:
                data = cls.parse_yaml(source.read_text(encoding="utf-8"))
                config = convert_legacy_config(data) if isinstance(data, dict) else None
            except FileNotFoundError:
                return  # The source can disappear between checking and reading.
            except (OSError, ValueError):
                raise ValueError(f"Invalid legacy agent config at {source}") from None
            if config is not None:
                cls._write_config(config, destination, imported=True)
                _log.info("Imported legacy agent settings from %s to %s", source, destination)

    @classmethod
    def _has_saved_config(cls, path: Path) -> bool:
        try:
            return bool(cls.parse_yaml(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MobileConfig:
        if data.get(_LEGACY_IMPORTED) is True:
            data = {key: value for key, value in data.items() if key != _LEGACY_IMPORTED}
        return MobileConfig.validate_file_data(data)

    @classmethod
    def _write_config(cls, config: MobileConfig, path: Path, *, imported: bool = False) -> Path:
        data = cls.to_dict(config)
        # Preserve explicitly configured keys only when persisting this private file.
        for field in ("langfuse_public_key", "langfuse_secret_key"):
            if key := getattr(config.tracing, field):
                data.setdefault("tracing", {})[field] = key.get_secret_value()
        try:
            previous = cls.parse_yaml(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            previous = None  # An explicit save may replace a missing or invalid file.
        if imported or (isinstance(previous, dict) and previous.get(_LEGACY_IMPORTED) is True):
            data[_LEGACY_IMPORTED] = True
        destination = path.resolve()
        temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False)
        try:
            with temp:
                yaml.safe_dump(data, temp, sort_keys=False)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, destination)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        return path

    @classmethod
    def to_dict(cls, config: MobileConfig) -> dict[str, Any]:
        if (
            config._recording_override is not None
            and config.recording.enabled == config._recording_override[1]
        ):
            config = config.model_copy(
                update={"recording": RecordingConfig(enabled=config._recording_override[0])}
            )
        data = config.model_dump(mode="json", exclude_defaults=True)
        MobileConfig.model_validate(data)
        return data

    @classmethod
    def parse_yaml(cls, text: str) -> object:
        try:
            data = yaml.load(text, Loader=_ConfigYAML)  # type: ignore[no-untyped-call]
        except yaml.YAMLError:
            raise ValueError("Invalid agents.yaml syntax") from None
        if data is None:
            return {}
        if type(data) is not dict:
            # Preserve the Pydantic error for a non-mapping document root.
            MobileConfig.model_validate(data)
        return data
