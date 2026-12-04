from importlib.metadata import EntryPoint

import pytest
from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator
from mobilerun.core.operator.helpers import plugins
from mobilerun.errors.operator_plugins import OperatorPluginError
from mobilerun.models.results import ExecutionResult, ExpectationVerdict
from pydantic import BaseModel

from mobilerun_agents import ExternalOperator
from tests.unit.device_fixtures import fake_device

PLUGIN_API_VERSION = 1


class Count(BaseModel):
    items: int


class InventoryOperator(Operator):
    def __init__(self, *, extensions=()):
        super().__init__(extensions=extensions)
        self.checks = []
        self.calls = []
        self.result = ExecutionResult[Count](success=True, output=Count(items=3), device="demo")

    def check(self, device):
        self.checks.append(device)

    async def _execute(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        self.calls.append((device, instruction, output, max_steps, timeout))
        if output is ExpectationVerdict:
            return ExecutionResult[ExpectationVerdict](
                success=True, output=ExpectationVerdict(passed=True, reason="found"), device="demo"
            )
        return self.result


class InvalidConstructor(InventoryOperator):
    def __init__(self, required):
        pytest.fail("signature must be checked before construction")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def install_plugin(monkeypatch):
    def install(plugin):
        monkeypatch.setitem(globals(), "fixture_plugin", plugin)
        entry = EntryPoint("inventory", f"{__name__}:fixture_plugin", "mobilerun.operators")

        def discover(group):
            assert group == "mobilerun.operators"
            return {entry.name: entry}

        monkeypatch.setattr(plugins, "discover", discover)

    return install


@pytest.mark.anyio
async def test_external_operator_passes_extensions_and_checks_once_per_invocation(install_plugin):
    instances = []
    supplied = []

    class Plugin(InventoryOperator):
        def __init__(self, *, extensions=()):
            supplied.append(extensions)
            super().__init__(extensions=extensions)
            instances.append(self)

    install_plugin(Plugin)
    extension = Extension()
    operator = ExternalOperator("inventory", extensions=[extension])
    assert not instances
    async with fake_device() as device:
        first = await operator.do(device, "Count items", output=Count, max_steps=4, timeout=2.5)
        second = await operator.do(device, "Count again")
        expectation = await operator.expect(device, "Items exist", timeout=1.5)
        [plugin] = instances
        assert first is second is plugin.result
        assert expectation.passed and expectation.reason == "found"
        assert supplied[0] is operator.extensions is plugin.extensions
        assert plugin.extensions == (extension,)
        assert len(plugin.checks) == 3 and all(checked is device for checked in plugin.checks)
        assert all(call[0] is device for call in plugin.calls)
        assert [call[1:] for call in plugin.calls[:2]] == [
            ("Count items", Count, 4, 2.5),
            ("Count again", None, None, None),
        ]
        assert plugin.calls[2][2:] == (ExpectationVerdict, None, 1.5)


@pytest.mark.anyio
async def test_external_operator_rejects_bad_pairing_before_dispatch(install_plugin):
    checks = []

    class Plugin(InventoryOperator):
        def check(self, device):
            checks.append(device)
            raise ValueError("unsupported fixture device")

        async def _execute(self, *args, **kwargs):
            pytest.fail("must not dispatch after a failed device check")

    install_plugin(Plugin)
    async with fake_device() as device:
        with pytest.raises(ValueError, match="unsupported fixture device"):
            await ExternalOperator("inventory").do(device, "Count items")
        assert len(checks) == 1 and checks[0] is device


@pytest.mark.anyio
@pytest.mark.parametrize(
    "plugin, match", [(Operator, "concrete Operator subclass"), (InvalidConstructor, "extensions=")]
)
async def test_external_operator_uses_framework_entry_validation(install_plugin, plugin, match):
    install_plugin(plugin)
    async with fake_device() as device:
        with pytest.raises(OperatorPluginError, match=match):
            await ExternalOperator("inventory").do(device, "Count items")
