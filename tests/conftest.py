"""Keep tests independent of the developer's configuration and credentials."""

import os
import tempfile
from pathlib import Path
from typing import NoReturn

import pytest


def _isolation_environment(root):
    home = root / "home"
    home.mkdir(exist_ok=True)
    config = root / "config"
    return {
        "DO_NOT_TRACK": "1",
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(root / "xdg-config"),
        "XDG_DATA_HOME": str(root / "xdg-data"),
        "XDG_CACHE_HOME": str(root / "xdg-cache"),
        "APPDATA": str(root / "appdata"),
        "LOCALAPPDATA": str(root / "localappdata"),
        "MOBILERUN_USER_CONFIG_DIR": str(config),
    }


def _secret_names():
    return [
        key
        for key in os.environ
        if key.startswith("MOBILERUN_")
        or key.endswith(("_API_KEY", "_TOKEN", "_SECRET_KEY", "_OAUTH_CREDENTIAL_PATH"))
        or key
        in {
            "LANGFUSE_PUBLIC_KEY",
            "OTEL_EXPORTER_OTLP_HEADERS",
            "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
            "ANDROID_HOME",
            "ANDROID_SDK_ROOT",
            "PHOENIX_URL",
            "PHOENIX_PROJECT_NAME",
            "phoenix_url",
            "phoenix_project_name",
        }
    ]


class RealEnv:
    """Private environment snapshot whose public representation contains names only."""

    def __init__(self, values):
        self.__values = values.copy()

    def __repr__(self):
        return f"RealEnv(keys={sorted(self.__values)!r})"

    __str__ = __repr__

    def apply(self, monkeypatch):
        __tracebackhide__ = True
        for name in self.__values:
            monkeypatch.setenv(name, self.__values[name])
        if not os.environ.get("MOBILERUN_API_KEY") and os.environ.get("MOBILERUN_API_KEY"):
            monkeypatch.setenv("MOBILERUN_API_KEY", os.environ["MOBILERUN_API_KEY"])


# Capture only in memory before collection-time isolation. Never write these to disk.
_real_secrets = RealEnv(
    {
        key: os.environ[key]
        for key in _secret_names()
        if key.endswith(("_API_KEY", "_TOKEN", "_SECRET_KEY")) or key == "LANGFUSE_PUBLIC_KEY"
    }
)
_real_android_sdk = (
    os.environ.get("ANDROID_HOME")
    or os.environ.get("ANDROID_SDK_ROOT")
    or str(Path.home() / "Library/Android/sdk")
)


def pytest_addoption(parser):
    parser.addoption("--smoke", action="store_true", help="Enable real smoke tests")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--smoke"):
        skip = pytest.mark.skip(reason="smoke tests: run with --smoke")
        for item in items:
            if "smoke" in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def real_env(monkeypatch, isolate_user_configuration, request):
    smoke_dir = Path(__file__).parent / "smoke"
    is_smoke = request.node.get_closest_marker("smoke") or request.node.path.is_relative_to(
        smoke_dir
    )
    if not request.config.getoption("--smoke") or not is_smoke:
        raise RuntimeError("real_env requires a smoke test and --smoke")
    _real_secrets.apply(monkeypatch)
    return _real_secrets


@pytest.fixture
def real_android_sdk():
    return _real_android_sdk


# Test modules can import application code during collection, before fixtures run.
_collection_home = tempfile.TemporaryDirectory(prefix="mobilerun-pytest-")
for _key in _secret_names():
    if not _key.startswith("MOBILERUN_SMOKE_"):
        os.environ.pop(_key, None)
os.environ.pop("MOBILERUN_CONFIG", None)  # base treats a set-but-missing override as an error
os.environ.update(_isolation_environment(Path(_collection_home.name)))


@pytest.fixture(autouse=True)
def isolate_user_configuration(tmp_path, monkeypatch, request):
    for key in _secret_names():
        if not (key.startswith("MOBILERUN_SMOKE_") and request.node.get_closest_marker("smoke")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("MOBILERUN_CONFIG", raising=False)
    for key, value in _isolation_environment(tmp_path).items():
        monkeypatch.setenv(key, value)


@pytest.fixture(autouse=True)
def isolate_device_discovery(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Hide real inventory and refuse attachment unless a test supplies a fake."""
    if request.node.get_closest_marker("smoke"):
        return
    import importlib.util

    if importlib.util.find_spec("mobilerun_core") is None:
        return
    from mobilerun_core import AsyncMobilerun, LocalDevices

    async def empty_inventory(*args: object, **kwargs: object) -> list[object]:
        return []

    async def no_ios(*args: object, **kwargs: object) -> NoReturn:
        raise ValueError("No iOS device found")

    async def refuse_attachment(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("unpatched device attachment in test")

    monkeypatch.setattr(AsyncMobilerun, "list_devices", empty_inventory)
    monkeypatch.setattr(AsyncMobilerun, "list_cloud_devices", empty_inventory)
    monkeypatch.setattr(LocalDevices, "discover_ios", no_ios)
    monkeypatch.setattr(LocalDevices, "ensure_portal_ready", refuse_attachment)
    monkeypatch.setattr(AsyncMobilerun, "connect", refuse_attachment)
