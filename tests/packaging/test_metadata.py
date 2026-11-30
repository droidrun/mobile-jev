import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def test_metadata():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    data = metadata["project"]
    assert data["name"] == "mobilerun-agents"
    assert data["requires-python"] == ">=3.11,<3.14"
    for raw in [*data["dependencies"], *sum(data["optional-dependencies"].values(), [])]:
        dependency = Requirement(raw)
        if dependency.name == "anthropic":
            assert {s.operator for s in dependency.specifier} == {">=", "<"}
            assert any(s.operator == "<" and s.version == "2" for s in dependency.specifier)
            continue
        (specifier,) = dependency.specifier
        assert specifier.operator == (
            "==" if dependency.name in {"mobilerun", "mobilerun-core", "mobilerun-sdk"} else ">="
        )
        assert "*" not in specifier.version
    assert {"mobilerun==0.9.0", "mobilerun-core==2.0.0", "mobilerun-sdk==6.4.0"} <= set(
        data["dependencies"]
    )
    assert not metadata.get("tool", {}).get("uv", {}).get("sources")
    groups = data["entry-points"]
    assert groups["mobilerun.operators"] == {
        "agent": "mobilerun_agents:AgentOperator",
        "planning": "mobilerun_agents:PlanningOperator",
    }
    assert set(groups["mobilerun.macro_handoff"]) == {"agent_macro"}
    assert set(groups["mobilerun.cli"]) == {"agent", "macro-agent"}
    assert "mobilerun.agents" not in groups
    assert not (ROOT / "package.json").exists()
