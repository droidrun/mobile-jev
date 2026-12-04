"""Give the agent a local inventory tool. Running this uses model tokens."""

import asyncio

from mobilerun.core.extensions import Extension, function
from mobilerun.models.results import ExecutionResult
from mobilerun_core import AsyncMobilerun
from pydantic import BaseModel

from mobilerun_agents import AgentOperator

# --- edit me ---
DEVICE_ID = "emulator-5554"
LABEL = "QA bench 3"
GOAL = "Read the inventory label with the bench tool and report it."


class Bench(Extension):
    default_name = "bench"

    @function
    async def inventory_label(self) -> str:
        """Read the inventory label for this bench."""
        return LABEL


async def main() -> None:
    async with AsyncMobilerun() as run:
        device = await run.connect(DEVICE_ID, backend="local-android-adb")
        bench = Bench()
        try:
            result: ExecutionResult[BaseModel] = await AgentOperator(extensions=(bench,)).do(
                device, GOAL
            )
            print(result.success, result.answer)
        finally:
            await bench.close()


if __name__ == "__main__":
    asyncio.run(main())
