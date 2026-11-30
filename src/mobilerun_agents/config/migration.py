"""One-time conversion of raw monolith agent settings; never writes config.yaml."""

from typing import Any

from pydantic import ValidationError

from .paths import legacy_prompt_reference
from .user_config import (
    AgentConfig,
    DecisionConfig,
    LLMProfile,
    MobileConfig,
    Section,
    TelemetryConfig,
    ToolsConfig,
    TracingConfig,
)

_AGENT_SECTIONS = {
    "agent",
    "llm_profiles",
    "tools",
    "external_agents",
    "telemetry",
    "tracing",
    "mcp",
    "safe_execution",
}
_LEGACY_LOGGING = {"save_trajectory", "trajectory_path", "rich_text", "trajectory_gifs"}
_COORDINATE_DEFAULTS = {"click_at", "click_area", "long_press_at"}
_PROVIDER_RENAMES = {"googlegenai": "gemini", "openailike": "openai_like"}
_TOOL_RENAMES = {
    "click": "tap_element",
    "click_at": "tap",
    "open_app": "start_app",
    "system_button": "key",
    "type_secret": "vault__type_secret",
}


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def upgrade_legacy_shapes(data: dict[str, Any]) -> None:
    """Apply the old agent migrations by field shape, not the shared file version."""
    agent = _mapping(data.get("agent"))
    profiles = _mapping(data.get("llm_profiles"))
    # v002: codeact became fast_agent; do not introduce an empty legacy section.
    for section in (agent, profiles):
        if "codeact" in section:
            section.setdefault("fast_agent", section.pop("codeact"))
    fast = _mapping(agent.get("fast_agent"))
    for key, filename in (("system_prompt", "system.jinja2"), ("user_prompt", "user.jinja2")):
        original = f"config/prompts/codeact/{filename}"
        intermediate = f"config/prompts/codeact/tools_{filename}"
        # v002's intermediate default also moved in v004; keep real CWD files.
        for old in (original, intermediate):
            if fast.get(key) == old:
                fast[key] = legacy_prompt_reference(old) or f"config/prompts/fast_agent/{filename}"
                break
    # v004: remove retired execution modes.
    # v002's parallel_tools default already matches AgentConfig; its codeact
    # default would immediately be removed by v004.
    for key in ("codeact", "safe_execution", "execution_timeout"):
        fast.pop(key, None)
    agent.pop("scripter", None)
    data.pop("safe_execution", None)
    for key in ("scripter", "text_manipulator"):
        profiles.pop(key, None)

    # v005: drop the old external-agent examples.
    external = _mapping(data.get("external_agents"))
    for key in ("mai_ui", "autoglm"):
        external.pop(key, None)

    # v006: the generated coordinate blocklist became a default sentinel.
    tools = _mapping(data.get("tools"))
    disabled = tools.get("disabled_tools")
    if (
        isinstance(disabled, list)
        and all(isinstance(name, str) for name in disabled)
        and set(disabled) == _COORDINATE_DEFAULTS
    ):
        tools["disabled_tools"] = None

    # v007: the manager's old default no longer pins the stateful prompt.
    manager = _mapping(agent.get("manager"))
    if manager.get("system_prompt") == "config/prompts/manager/system.jinja2":
        manager["system_prompt"] = None

    # v008: relocate compatible bundled assets, preserving CWD overrides.
    for section in (agent, *(_mapping(value) for value in agent.values())):
        for key in ("system_prompt", "user_prompt"):
            if isinstance(value := section.get(key), str):
                if (prompt := legacy_prompt_reference(value)) is not None:
                    section[key] = prompt


def _supported_fields(model: type[Section], source: dict[str, Any]) -> dict[str, Any]:
    """Retain recognized settings without letting malformed legacy fields block import."""
    result = {}
    for key in model.model_fields:
        if key not in source:
            continue
        try:
            model.model_validate({key: source[key]})
        except ValidationError:
            continue
        result[key] = source[key]
    return result


def _profiles(source: object) -> dict[str, LLMProfile]:
    result = {}
    for name, raw in _mapping(source).items():
        profile = _mapping(raw)
        provider = profile.get("provider")
        if (
            not isinstance(name, str)
            or not isinstance(provider, str)
            or profile.get("auth_mode") == "oauth"
        ):
            continue
        family = profile.get("provider_family")
        if family in ("minimax", "zai"):
            provider = family
        provider = _PROVIDER_RENAMES.get(provider.lower(), provider.lower())
        values: dict[str, Any] = {
            key: profile[key]
            for key in ("model", "temperature", "reasoning", "vision")
            if key in profile
        }
        if base_url := profile.get("api_base") or profile.get("base_url"):
            values["base_url"] = base_url
        try:
            result[name] = LLMProfile.model_validate({"provider": provider, **values})
        except ValidationError:
            continue
    return result


def _agent_fields(data: dict[str, Any]) -> dict[str, Any]:
    fast = _mapping(data.get("fast_agent"))
    raw = {
        **({"settle_delay": data["after_sleep_action"]} if "after_sleep_action" in data else {}),
        **fast,
        **data,
    }
    agent = _supported_fields(AgentConfig, raw)
    decision = _mapping(data.get("decision"))
    agent["decision"] = _supported_fields(DecisionConfig, decision)
    for section in (agent, agent["decision"]):
        for key, value in list(section.items()):
            if not key.endswith("_prompt"):
                continue
            if isinstance(value, str) and (prompt := legacy_prompt_reference(value)) is not None:
                section[key] = prompt
            else:
                section.pop(key)
    return agent


def convert_legacy_config(data: dict[str, Any]) -> MobileConfig | None:
    """Translate supported legacy settings; retired settings stay in the source file."""
    logging = _mapping(data.get("logging"))
    if not (_AGENT_SECTIONS & data.keys() or _LEGACY_LOGGING & logging.keys()):
        return None
    upgrade_legacy_shapes(data)

    raw_agent = _mapping(data.get("agent"))
    raw_tools = _mapping(data.get("tools"))
    tools = _supported_fields(ToolsConfig, raw_tools)
    if "exclude" not in tools:
        disabled = raw_tools.get("disabled_tools")
        if isinstance(disabled, list) and all(isinstance(name, str) for name in disabled):
            tools["exclude"] = [_TOOL_RENAMES.get(name, name) for name in disabled]

    profiles = _profiles(data.get("llm_profiles"))
    setup = {}
    if raw_agent.get("reasoning") is True and {"manager", "executor"} <= profiles.keys():
        setup = {"planner": "manager", "executor": "executor"}
    elif "fast_agent" in profiles:
        setup = {"selector": "fast_agent"}

    recording = {}
    if (trajectory := logging.get("save_trajectory")) in ("none", "step", "action"):
        recording = {"enabled": trajectory != "none"}
    return MobileConfig.model_validate(
        {
            "agent": _agent_fields(raw_agent),
            "analytics": _supported_fields(TelemetryConfig, _mapping(data.get("telemetry"))),
            "tracing": _supported_fields(TracingConfig, _mapping(data.get("tracing"))),
            "tools": tools,
            "profiles": profiles,
            "setups": {"legacy": setup} if setup else {},
            "default_setup": "legacy" if setup else None,
            "recording": recording,
        }
    )
