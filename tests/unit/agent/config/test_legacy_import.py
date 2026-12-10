import ast
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.screen import ScreenProvider

from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.device_fixtures import fake_device


@pytest.fixture(params=range(1, 9), ids=lambda version: f"v{version:03}")
def legacy(request):
    # Snapshots after each historic base transform (v3 only adds device.auto_setup).
    version = request.param
    role = "codeact" if version < 2 else "fast_agent"
    prompt = (
        "config/prompts/codeact/system.jinja2"
        if version < 2
        else (
            "config/prompts/codeact/tools_system.jinja2"
            if version < 4
            else "config/prompts/fast_agent/system.jinja2"
        )
    )
    fast = {"parallel_tools": False, "system_prompt": prompt}
    profiles = {
        role: {
            "provider": "GoogleGenAI",
            "model": "example-model",
            "kwargs": {"api_key": "SENTINEL_SECRET"},
        }
    }
    agent = {
        role: fast,
        "streaming": False,
        "max_steps": 9,
        "manager": {
            "system_prompt": None if version >= 7 else "config/prompts/manager/system.jinja2"
        },
        "decision": {
            "system_prompt": f"{'assets' if version >= 8 else 'config'}/prompts/decision/system.jinja2"
        },
    }
    if version < 2:
        fast.update(safe_execution=True, execution_timeout=10)
    if 2 <= version < 4:
        fast["codeact"] = False
    if version < 4:
        agent["scripter"] = {}
        profiles["text_manipulator"] = {"provider": "OpenAI", "model": "removed"}
    data = {
        "agent": agent,
        "llm_profiles": profiles,
        "device": {"platform": "ios", **({"auto_setup": True} if version >= 3 else {})},
        "external_agents": {"example": {"api_key": "SENTINEL_SECRET"}},
        "tools": {
            "disabled_tools": ["click_at", "click_area", "long_press_at"] if version < 6 else None,
            "wait_duration": 2,
        },
        "telemetry": {"enabled": False},
        "tracing": {"langfuse_secret_key": "SENTINEL_SECRET"},
        "logging": {"level": "debug", "save_trajectory": "none"},
    }
    if version < 5:
        data["external_agents"]["mai_ui"] = {}
        data["external_agents"]["autoglm"] = {}
    if version >= 2:
        data["_version"] = version
    return data


def write_source(data):
    source = ConfigLoader.get_user_config_dir() / "config.yaml"
    source.parent.mkdir(exist_ok=True)
    source.write_text("# retain this comment byte for byte\n" + yaml.safe_dump(data))
    return source


def test_imports_historic_shapes_once(legacy, caplog):
    source = write_source(legacy)
    original = source.read_bytes()
    destination = ConfigLoader.get_user_config_path()
    with caplog.at_level("INFO"):
        config = ConfigLoader.load()
        assert config.agent.max_steps == 9
        assert config.agent.streaming is config.agent.parallel_tools is False
        assert config.agent.system_prompt == "assets/prompts/fast_agent/system.jinja2"
        assert config.agent.decision.system_prompt == "assets/prompts/decision/system.jinja2"
        assert config.recording.enabled is False
        assert config.tracing.langfuse_secret_key.get_secret_value() == "SENTINEL_SECRET"
        assert "SENTINEL_SECRET" not in config.model_dump_json()
        assert config.tools.exclude is None and config.tools.wait_duration == 2
        assert list(config.profiles) == ["fast_agent"]
        assert config.profiles["fast_agent"].provider == "gemini"
        assert config.setups[config.default_setup].selector == "fast_agent"
        assert source.read_bytes() == original
        stored = yaml.safe_load(destination.read_text())
        assert set(stored) == {
            "_legacy_imported",
            "agent",
            "profiles",
            "setups",
            "default_setup",
            "tools",
            "tracing",
            "recording",
        }
        assert "kwargs" not in stored["profiles"]["fast_agent"]
        source.write_text("agent: {max_steps: 24}\n")
        ConfigLoader.save(type(config)())
        assert ConfigLoader.load().agent.max_steps == 25
    messages = [item.message for item in caplog.records if str(source) in item.message]
    assert len(messages) == 1 and str(destination) in messages[0]
    assert "SENTINEL_SECRET" not in caplog.text


def test_historic_steps_are_shape_based_and_idempotent(legacy):
    from mobilerun_agents.config.migration import upgrade_legacy_shapes

    data = deepcopy(legacy)
    data["_version"] = 999  # The base can advance this without migrating agent data.
    upgrade_legacy_shapes(data)
    assert data["agent"]["fast_agent"] == {
        "parallel_tools": False,
        "system_prompt": "assets/prompts/fast_agent/system.jinja2",
    }
    assert data["agent"]["manager"]["system_prompt"] is None
    assert "text_manipulator" not in data["llm_profiles"]
    assert list(data["external_agents"]) == ["example"]
    snapshot = deepcopy(data)
    upgrade_legacy_shapes(data)
    assert data == snapshot


@pytest.mark.parametrize(
    "data", [None, {"device": {"platform": "ios"}, "logging": {"level": "debug"}}]
)
def test_fresh_install_without_agent_sections_has_no_writes(data):
    if data is not None:
        write_source(data)
    assert ConfigLoader.load().agent.max_steps == 25
    assert not ConfigLoader.get_user_config_path().exists()


def test_populated_or_explicit_agent_file_is_not_replaced(tmp_path, monkeypatch):
    write_source({"telemetry": {"enabled": False}})
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("{}\n")
    assert ConfigLoader.load(str(explicit)).recording.enabled is True
    destination = ConfigLoader.get_user_config_path()
    destination.write_text("# keep this\nagent: {max_steps: 7}\n")

    def unexpected_lock(path):
        pytest.fail("A read of an existing agent config must not require write access")

    monkeypatch.setattr(ConfigLoader, "_lock", unexpected_lock)
    assert ConfigLoader.load().agent.max_steps == 7
    assert destination.read_text() == "# keep this\nagent: {max_steps: 7}\n"


def test_first_update_imports_empty_destination_with_cwd_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prompt = Path("config/prompts/fast_agent/system.jinja2")
    prompt.parent.mkdir(parents=True)
    prompt.write_text("Custom prompt")
    write_source({"agent": {"fast_agent": {"system_prompt": str(prompt)}}})
    ConfigLoader.get_user_config_path().write_text("{}\n")
    ConfigLoader.update(lambda config: setattr(config.agent, "max_steps", 8))
    config = ConfigLoader.load()
    assert config.agent.system_prompt == str(tmp_path / prompt)
    assert config.agent.max_steps == 8


def test_alternate_legacy_path_and_absolute_prompt(tmp_path, monkeypatch):
    prompt = tmp_path / "user.jinja2"
    prompt.write_text("Custom prompt")
    source = tmp_path / "alternate.yaml"
    source.write_text(f"agent: {{fast_agent: {{system_prompt: {prompt}}}}}\n")
    monkeypatch.setenv("MOBILERUN_CONFIG", str(source))
    assert ConfigLoader.load().agent.system_prompt == str(prompt)


def test_legacy_codeact_cwd_override_survives_path_rename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prompt = Path("config/prompts/codeact/system.jinja2")
    prompt.parent.mkdir(parents=True)
    prompt.write_text("Custom prompt")
    write_source({"agent": {"codeact": {"system_prompt": str(prompt)}}})
    assert ConfigLoader.load().agent.system_prompt == str(tmp_path / prompt)


def test_planning_profiles_and_explicit_tool_exclusions_import(caplog):
    write_source(
        {
            "agent": {
                "reasoning": True,
                "fast_agent": {"system_prompt": "config/prompts/missing.jinja2"},
            },
            "llm_profiles": {
                "manager": {"provider": "OpenAI", "model": "plan"},
                "executor": {"provider": "OpenAI", "model": "act"},
                "unsafe": {
                    "provider": "OpenAILike",
                    "model": "act",
                    "base_url": "https://SENTINEL_SECRET@localhost",
                },
            },
            "tools": {"disabled_tools": ["click_at", "click_area", "long_press_at", "wait"]},
        }
    )
    config = ConfigLoader.load()
    assert config.tools.exclude == ["tap", "click_area", "long_press_at", "wait"]
    assert set(config.profiles) == {"manager", "executor"}
    assert config.setups[config.default_setup].planner == "manager"
    assert config.setups[config.default_setup].executor == "executor"
    assert config.agent.system_prompt == "assets/prompts/fast_agent/system.jinja2"
    assert "SENTINEL_SECRET" not in caplog.text + ConfigLoader.get_user_config_path().read_text()


@pytest.mark.parametrize(
    ("source_field", "old_name", "model_name"),
    [
        ("disabled_tools", "click", "tap_element"),
        ("disabled_tools", "click_at", "tap"),
        ("disabled_tools", "type", "type"),
        ("disabled_tools", "input_text", "type"),
        ("disabled_tools", "open_app", "start_app"),
        ("disabled_tools", "system_button", "key"),
        ("disabled_tools", "list_apps", "list_apps"),
        ("exclude", "input_text", "type"),
    ],
)
def test_imported_exclusion_removes_the_model_tool(source_field, old_name, model_name):
    write_source({"tools": {source_field: [old_name]}})
    config = ConfigLoader.load()
    phone = fake_device()
    screen = StepScreen(ScreenProvider(phone))
    assert model_name in ToolRegistry.from_tools(phone, (), ToolsConfig(), screen=screen).by_name
    assert model_name not in ToolRegistry.from_tools(phone, (), config.tools, screen=screen).by_name


def test_imported_type_secret_exclusion_removes_default_vault_aliases():
    write_source({"tools": {"disabled_tools": ["type_secret"]}})
    config = ConfigLoader.load()
    phone = fake_device()
    extensions = (DictCredentials({"work": "SYNTHETIC_VALUE"}, device=phone),)
    default = ToolRegistry.from_tools(phone, (), ToolsConfig(), extensions=extensions)
    assert "vault__type_secret_work" in default.by_name
    offered = ToolRegistry.from_tools(phone, (), config.tools, extensions=extensions).by_name
    assert "vault__type_secret_work" not in offered
    assert "vault__list" in offered


def test_existing_agent_file_excludes_type_for_input_text(tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text("tools: {exclude: [input_text]}\n")
    phone = fake_device()
    config = ConfigLoader.load(str(path))
    assert "type" in ToolRegistry.from_tools(phone, (), ToolsConfig()).by_name
    offered = ToolRegistry.from_tools(phone, (), config.tools).by_name
    assert "type" not in offered
    assert "tap" in offered


def test_malformed_legacy_yaml_does_not_echo_input(caplog):
    source = write_source({})
    source.write_text("agent: [SENTINEL_SECRET\n")
    with pytest.raises(ValueError, match="Invalid legacy agent config") as caught:
        ConfigLoader.load()
    assert "SENTINEL_SECRET" not in str(caught.value) + caplog.text
    assert not ConfigLoader.get_user_config_path().exists()


def test_addon_imports_no_base_config_model_or_agent_path_helper():
    root = Path(__file__).resolve().parents[4] / "src" / "mobilerun_agents"
    allowed = {
        "mobilerun.config.env": {"secret_value"},
        "mobilerun.config.file": {"ConfigFile"},
        "mobilerun.config.settings": {"get_settings"},
    }
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (module := node.module):
                if module.startswith("mobilerun.config") or module == "mobilerun.utils.paths":
                    assert {alias.name for alias in node.names} <= allowed.get(module, set()), path
            if isinstance(node, ast.Import):
                assert not any(
                    alias.name.startswith("mobilerun.config") for alias in node.names
                ), path
