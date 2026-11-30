"""Scope consent for model-selected indexed taps to one device handle."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from mobilerun_core import AsyncDevice

from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.action_selector.decision_model.base import DecisionSelector
from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.config.user_config import ToolsConfig


class IndexedTapApproval:
    """Deny core requests except indexed taps on the armed handle."""

    def __init__(self) -> None:
        self._scope: str | None = None
        self._active: object | None = None
        self._grant: ContextVar[object | None] = ContextVar("indexed_tap_grant", default=None)

    @staticmethod
    def offers_indexed_taps(selector: ActionSelector, tools: ToolsConfig) -> bool:
        """Report whether the selector is configured to offer indexed taps."""
        if "tap_element" in (tools.exclude or ()):
            return False
        if isinstance(selector, DelegatingSelector):
            return IndexedTapApproval.offers_indexed_taps(
                selector.primary, tools
            ) or IndexedTapApproval.offers_indexed_taps(selector.delegate, tools)
        if isinstance(selector, DecisionSelector) and "tap_element" in selector.exclude:
            return False
        return isinstance(selector, (DecisionSelector, LLMSelector)) and selector.vision != "only"

    async def __call__(self, action: str, args: dict[str, Any]) -> bool:
        return (
            self._scope is not None
            and self._grant.get() is self._active
            and action == "device.tap_element"
            and args.get("observation_device_id") == self._scope
        )

    @contextmanager
    def arm(self, device: AsyncDevice) -> Iterator[None]:
        """Grant access for one run; reject another grant until it exits."""
        if self._scope is not None:
            raise RuntimeError("Indexed tap approval is already armed")
        if not device.supports("tap_element") or not device.state_provider.tree_supported:
            yield
            return
        self._scope = device.observation_device_id
        self._active = object()
        token = self._grant.set(self._active)
        try:
            yield
        finally:
            self._scope = None
            self._active = None
            self._grant.reset(token)
