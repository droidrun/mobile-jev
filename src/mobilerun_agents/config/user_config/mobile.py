from typing import Self

from pydantic import Field, PrivateAttr, ValidationError, model_validator

from ..utils.validation.errors import OldConfigKeys
from ..utils.validation.profile import profile_validation_message
from .agent import AgentConfig
from .decision_profile import DecisionProfile
from .llm_profile import LLMProfile
from .memory import MemoryConfig
from .section import Section
from .services import RecordingConfig, TracingConfig
from .setup import SetupConfig
from .tools import ToolsConfig

Profile = DecisionProfile | LLMProfile


class MobileConfig(Section):
    _recording_override: tuple[bool, bool] | None = PrivateAttr(default=None)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    profiles: dict[str, Profile] = Field(default_factory=dict)
    setups: dict[str, SetupConfig] = Field(default_factory=dict)
    default_setup: str | None = None
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)

    @model_validator(mode="after")
    def _references(self) -> Self:
        if self.default_setup is not None and self.default_setup not in self.setups:
            raise ValueError(f"Unknown setup {self.default_setup!r} for default_setup")
        for name, setup in self.setups.items():
            for role in ("selector", "executor", "planner", "delegate"):
                reference = getattr(setup, role)
                if reference is None:
                    continue
                if reference not in self.profiles:
                    raise ValueError(f"Unknown profile {reference!r} for {role} in setup {name!r}")
                if role in {"planner", "delegate"} and self.profiles[reference].kind != "llm":
                    raise ValueError(f"Setup {name!r}: {role} must be an LLM profile")
            if setup.delegate and self.profiles[setup.action_profile].kind != "decision":
                raise ValueError(f"Setup {name!r}: a delegate requires a decision model profile")
        return self

    @classmethod
    def validate_file_data(cls, data: object) -> Self:
        if type(data) is dict:
            if "analytics" in data:
                raise OldConfigKeys(
                    "Remove analytics from agents.yaml. Set DO_NOT_TRACK=1 to disable telemetry."
                )
            if "checkpoints" in data:
                raise OldConfigKeys(
                    "Replace checkpoints.enabled with recording.enabled in agents.yaml."
                )
            memory = data.get("memory")
            if type(memory) is dict:
                if "blocks" in memory:
                    raise OldConfigKeys(
                        "Delete memory.blocks; list blocks under memory.executor.blocks"
                    )
                for role, old, new in (
                    ("executor", "history", "history.steps"),
                    ("planner", "history", "subgoal_history.subgoals"),
                ):
                    section = memory.get(role)
                    if type(section) is dict and old in section:
                        raise OldConfigKeys(
                            f"Move memory.{role}.{old} to memory.{role}.options.{new} in agents.yaml."
                        )
            agent = data.get("agent")
            planning = agent.get("planning") if type(agent) is dict else None
            if type(planning) is dict and "max_planner_turns" in planning:
                raise OldConfigKeys(
                    "Delete agent.planning.max_planner_turns from agents.yaml; "
                    "planner turns now count against agent.planning_max_steps."
                )
            if {"llm_profiles", "decision_profiles", "default_" + "llm"} & data.keys() or (
                type(agent) is dict and {"selector", "delegation"} & agent.keys()
            ):
                raise OldConfigKeys(
                    "Config uses old keys; run: mobilerun agent profiles add … / agent configure …"
                )
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            if message := profile_validation_message(exc):
                raise ValueError(message) from None
            raise
