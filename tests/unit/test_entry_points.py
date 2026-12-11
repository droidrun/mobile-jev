"""The add-on advertises importable plugins for the base package."""

import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import click
from mobilerun.core.operator.helpers.plugins import load_operator_entry


def test_declared_entry_points_are_importable():
    config = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    groups = config["project"]["entry-points"]
    assert set(groups["mobilerun.cli"]) == {"agent", "macro-agent"}
    assert set(groups["mobilerun.macro_handoff"]) == {"agent_macro"}
    assert "mobilerun.agents" not in groups
    assert "agent_macro" not in groups.get("mobilerun.operators", {})
    for group, entries in groups.items():
        for name, target in entries.items():
            entry = EntryPoint(name=name, value=target, group=group)
            if group == "mobilerun.operators":
                load_operator_entry(entry)
                continue
            plugin = entry.load()
            assert (
                isinstance(plugin, click.Command) if group == "mobilerun.cli" else callable(plugin)
            )


def test_agent_macro_entry_point_accepts_resolved_target(monkeypatch, tmp_path):
    import importlib

    from mobilerun.core.extensions import Extension

    from mobilerun_agents.config.user_config import MobileConfig

    replay_module = importlib.import_module("mobilerun_agents.cli.macro_agent.replay")

    config = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    group = "mobilerun.macro_handoff"
    value = config["project"]["entry-points"][group]["agent_macro"]
    handoff = EntryPoint(name="agent_macro", value=value, group=group).load()
    loaded_config = MobileConfig()
    monkeypatch.setattr(replay_module, "load_config", lambda: loaded_config)
    calls = []
    monkeypatch.setattr(replay_module, "run_replay", lambda *a, **kw: calls.append((a, kw)))
    options = dict(
        path=str(tmp_path / "inbox" / "v3.jsonl"),
        target="serial",
        device_kind="android",
        delay=0.1,
        start_from=1,
        max_steps=None,
        debug=False,
        dry_run=False,
        state_timeout=1.0,
        state_threshold=0.5,
        config_path="base-credentials.yaml",
        yes=True,
        extensions=(Extension(name="fixture"),),
    )
    handoff(provider="openai", model="example", **options)
    assert len(calls) == 1
    config = calls[0][1].pop("config")
    assert calls[0][1].pop("hitl_gate") is calls[0][1].pop("indexed_tap_approval")
    assert calls[0][1] == dict(options, mask_recordings=False, mask_screens=False)
    assert not loaded_config.profiles
    assert config.profiles["recovery"].model == "example"


def test_agent_group_has_no_macro_alias():
    from mobilerun_agents.cli.agent.group import agent

    with click.Context(agent) as ctx:
        assert agent.list_commands(ctx) == ["configure", "profiles", "providers", "run"]
        assert agent.get_command(ctx, "task") is None
        assert agent.get_command(ctx, "replay") is None
