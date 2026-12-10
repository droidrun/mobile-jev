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
        specifiers = {(item.operator, item.version) for item in dependency.specifier}
        if dependency.name in {"mobilerun", "mobilerun-core", "mobilerun-sdk"}:
            floors = {"mobilerun": "0.9.0", "mobilerun-core": "2.0.0", "mobilerun-sdk": "6.4.0"}
            ceilings = {"mobilerun": "0.10", "mobilerun-core": "3", "mobilerun-sdk": "7"}
            assert (">=", floors[dependency.name]) in specifiers
            assert ("<", ceilings[dependency.name]) in specifiers
        else:
            assert len(specifiers) == 1
            assert next(iter(specifiers))[0] == ">="
    sources = metadata["tool"]["uv"]["sources"]
    assert sources == {
        "mobilerun": {
            "git": "https://github.com/Cyro292/mobilerun.git",
            "rev": "0091f4844cc55c783eb7947ce9e2b4e5768619bc",
        },
        "mobilerun-core": {
            "git": "https://github.com/droidrun/mobilerun-core.git",
            "rev": "c6803d2cd81cbfcfb66effdaa88fe9493fe9a131",
        },
    }
    groups = data["entry-points"]
    assert groups["mobilerun.operators"] == {
        "agent": "mobilerun_agents:AgentOperator",
        "planning": "mobilerun_agents:PlanningOperator",
    }
    assert set(groups["mobilerun.macro_handoff"]) == {"agent_macro"}
    assert set(groups["mobilerun.cli"]) == {"agent", "macro-agent"}
    assert "mobilerun.agents" not in groups
    assert not (ROOT / "package.json").exists()
