"""Load agent settings without rewriting the shared device configuration."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from mobilerun.config.file import ConfigFile
from mobilerun.config.settings import get_settings

from .migration import convert_legacy_config
from .settings import get_agent_settings
from .user_config import MobileConfig, RecordingConfig

_log = logging.getLogger(__name__)
_LEGACY_IMPORTED = "_legacy_imported"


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


class ConfigLoader(ConfigFile[MobileConfig]):
    CONFIG_FILE = "agents.yaml"
    config_type = MobileConfig

    @classmethod
    def load(cls, config_path: str | None = None) -> MobileConfig:
        if config_path is None and (resolved := cls._override.get()) is not None:
            return resolved
        if not config_path:
            cls._import_legacy()
        config = super().load(config_path)
        enabled = get_agent_settings().MOBILERUN_AGENT_RECORDING_ENABLED
        if enabled is not None and enabled != config.recording.enabled:
            effective = config.model_copy(update={"recording": RecordingConfig(enabled=enabled)})
            effective._recording_override = (config.recording.enabled, enabled)
            return effective
        return config

    @classmethod
    def update(cls, edit: Callable[[MobileConfig], None]) -> Path:
        cls._import_legacy()
        return super().update(edit)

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
        with cls._lock(destination):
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
                cls._save_dict({**cls.to_dict(config), _LEGACY_IMPORTED: True}, destination)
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
        return cls.config_type.validate_file_data(data)

    @classmethod
    def _save_config(cls, config: MobileConfig, path: Path) -> Path:
        data = cls.to_dict(config)
        try:
            previous = cls.parse_yaml(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            previous = None  # An explicit save may replace a missing or invalid file.
        if isinstance(previous, dict) and previous.get(_LEGACY_IMPORTED) is True:
            data[_LEGACY_IMPORTED] = True
        return cls._save_dict(data, path)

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
        cls.config_type.model_validate(data)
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
            cls.config_type.model_validate(data)
        return data
