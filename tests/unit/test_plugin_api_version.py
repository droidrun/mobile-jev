import importlib
import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from mobilerun.addons.plugins import load_entry

_PROJECT = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
_ENTRIES = [
    EntryPoint(name=name, value=value, group=group)
    for group, entries in _PROJECT["project"]["entry-points"].items()
    for name, value in entries.items()
]


def test_entry_point_modules_declare_supported_plugin_api_version() -> None:
    assert _ENTRIES
    for module_name in {entry.module for entry in _ENTRIES}:
        module = importlib.import_module(module_name)
        assert module.PLUGIN_API_VERSION == 1


@pytest.mark.parametrize(
    "entry",
    _ENTRIES,
    ids=lambda entry: f"{entry.group}:{entry.name}",
)
def test_framework_loads_addon_entry_point(entry: EntryPoint) -> None:
    assert callable(load_entry(entry))
