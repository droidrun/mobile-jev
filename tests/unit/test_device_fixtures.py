import asyncio
from dataclasses import replace

import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun, HitlDenied, Secret, UnsupportedOperation


def test_driver_routes_calls_without_retaining_input() -> None:
    from tests.unit.device_fixtures import FakeDriver, fake_device

    async def run() -> None:
        driver = FakeDriver()
        async with fake_device(driver=driver) as device:
            await device.tap(10, 20)
            await device.type("ordinary-canary")
            assert (await device.observe(screenshot=True)).screenshot
            await device.type_secret(Secret("secret-canary"))
        assert driver.calls[0] == ("tap", (10, 20), {})
        assert [args for verb, args, _ in driver.calls if verb == "input_text"] == [
            ("[redacted]",),
            ("[redacted]",),
        ]

    asyncio.run(run())


def test_driver_distinguishes_failure_from_unsupported() -> None:
    from tests.unit.device_fixtures import FakeDriver, fake_device

    async def run() -> None:
        driver = FakeDriver(supported={"tap"}, failures={"tap": RuntimeError("scripted")})
        async with fake_device(driver=driver) as device:
            with pytest.raises(UnsupportedOperation):
                await device.key("home")
            with pytest.raises(RuntimeError, match="scripted"):
                await device.tap(10, 20)
        assert driver.calls == [("tap", (10, 20), {})]

    asyncio.run(run())


def test_provider_replays_script_and_distinct_final_state() -> None:
    from tests.unit.device_fixtures import ScriptedStateProvider, fake_device

    async def run() -> None:
        async with fake_device() as source:
            first = await source.observe(screenshot=True)
            second = replace(first, focused_app="next.app")
            final = replace(first, focused_app="final.app")
        provider = ScriptedStateProvider(
            first, RuntimeError("screen read failed"), second, final=final
        )
        async with fake_device(state_provider=provider) as device:
            observed = await device.observe()
            assert observed.focused_app == "example.app"
            assert observed.screenshot is None
            assert observed.geometry.screenshot_size is None
            with pytest.raises(RuntimeError, match="screen read failed"):
                await device.observe()
            assert await device.observe(screenshot=True) == second
            assert await device.observe(screenshot=True) == second
            assert await device.state_provider.get_final_state(screenshot=True) == final
        assert provider.calls == [
            ("get_state", False),
            ("get_state", False),
            ("get_state", True),
            ("get_state", True),
            ("get_final_state", True),
        ]

    asyncio.run(run())


def test_fake_device_passes_through_hitl_gate() -> None:
    from tests.unit.device_fixtures import FakeDriver, fake_device

    async def run() -> None:
        driver = FakeDriver()
        async with fake_device(driver=driver) as device:
            with pytest.raises(HitlDenied):
                await device.uninstall_app("example.app")
        assert not driver.calls

        async def approve(action: str, args: dict[str, object]) -> bool:
            return action == "device.uninstall_app" and args == {
                "device_id": "memory",
                "app_id": "example.app",
            }

        async with fake_device(driver=driver, hitl_gate=approve) as device:
            await device.uninstall_app("example.app")
        assert driver.calls == [("uninstall_app", ("example.app",), {})]

    asyncio.run(run())


def test_cli_guard_blocks_attachment_and_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.device_fixtures import fake_device

    async def run() -> None:
        async with AsyncMobilerun() as owner:
            assert await owner.list_devices(scope="all") == []
            with pytest.raises(AssertionError, match="unpatched device attachment"):
                await owner.connect("fixture")
            with pytest.raises(AssertionError, match="unpatched device attachment"):
                await owner.local.ensure_portal_ready("fixture", client_version="test")

            async def connect(self: AsyncMobilerun, device_id: str) -> AsyncDevice:
                assert device_id == "fixture"
                return fake_device()

            monkeypatch.setattr(AsyncMobilerun, "connect", connect)
            async with await owner.connect("fixture") as device:
                assert device.supports("tap")

    asyncio.run(run())
