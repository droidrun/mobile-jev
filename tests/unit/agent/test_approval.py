import asyncio

import pytest

from mobilerun_agents.agent.approval import IndexedTapApproval
from tests.unit.device_fixtures import fake_device


@pytest.mark.anyio
async def test_overlapping_indexed_tap_grants_are_rejected():
    approval = IndexedTapApproval()
    async with fake_device() as first, fake_device() as second:
        args = {"observation_device_id": first.observation_device_id}
        other = {"observation_device_id": second.observation_device_id}
        with approval.arm(first):
            with pytest.raises(RuntimeError, match="already armed"):
                with approval.arm(second):
                    pass
            assert await approval("device.tap_element", args)
            assert not await approval("device.tap_element", other)
        assert not await approval("device.tap_element", args)
        assert not await approval("device.tap_element", other)


@pytest.mark.anyio
async def test_indexed_tap_grant_clears_when_the_armed_task_is_cancelled():
    approval = IndexedTapApproval()
    entered = asyncio.Event()
    after_exit = asyncio.Event()
    async with fake_device() as device:
        args = {"observation_device_id": device.observation_device_id}

        async def run():
            with approval.arm(device):
                assert await asyncio.create_task(approval("device.tap_element", args))

                async def descendant():
                    await after_exit.wait()
                    return await approval("device.tap_element", args)

                child = asyncio.create_task(descendant())
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    children.append(child)

        children = []
        task = asyncio.create_task(run())
        await entered.wait()
        unrelated = await approval("device.tap_element", args)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not await approval("device.tap_element", args)
        with approval.arm(device):
            assert await approval("device.tap_element", args)
            after_exit.set()
            assert not await children[0]
        assert not await approval("device.tap_element", args)
        assert not unrelated
