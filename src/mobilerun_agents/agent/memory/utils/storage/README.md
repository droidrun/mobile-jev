# Storage

**Purpose:** Create isolated and redacted in-memory SQLite storage.

**What belongs here / what doesn't:** Keep this code scoped to the package; orchestration remains with its callers.

**Contents:**

- `connection.py` — Marks the memory connection worker for log filtering.
- `engine.py` — Owns SQLAlchemy engine configuration.
- `privacy.py` — Scrubs newly recognized secrets from active and archived chat turns before replay.


**Examples:** See the [parent package](../README.md) for usage.

**Depends on / used by:** Used by the parent package and its consumers.
