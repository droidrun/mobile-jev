import logging
from threading import current_thread

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from .connection import MemoryConnection


def _allow_driver_log(record: logging.LogRecord) -> bool:
    return record.levelno >= logging.WARNING or not getattr(
        current_thread(), "_mobilerun_memory_connection", False
    )


def private_engine() -> AsyncEngine:
    logging.getLogger("aiosqlite").addFilter(_allow_driver_log)
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        hide_parameters=True,
        connect_args={"factory": MemoryConnection},
    )
    # SQLAlchemy DEBUG includes result rows, even with hide_parameters=True.
    # An unregistered logger cannot inherit the host's log level or handlers.
    logger = logging.Logger("mobilerun.memory.sql", level=logging.WARNING)
    logger.propagate = False
    engine.sync_engine.logger = logger
    return engine
