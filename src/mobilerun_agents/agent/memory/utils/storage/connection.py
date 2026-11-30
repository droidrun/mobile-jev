import sqlite3
from threading import current_thread
from typing import Any


class MemoryConnection(sqlite3.Connection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # aiosqlite logs bound parameters from its dedicated connection thread.
        vars(current_thread())["_mobilerun_memory_connection"] = True
