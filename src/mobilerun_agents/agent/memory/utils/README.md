# Memory utilities

**Purpose:** Support run-memory construction and rendering.

**What belongs here / what doesn't:** Rendering, built-in block factories and SQLite setup belong here; workflow state does not.

**Contents:** [`blocks/`](blocks/README.md) builds blocks and collects their tools; [`rendering/`](rendering/README.md) reads and formats memory; [`storage/`](storage/README.md) configures SQLite; [`subgoals/`](subgoals/README.md) labels subgoal outcomes.

**Examples:** `status_label(status)` renders `Unfinished` for an abstained subgoal.

**Depends on / used by:** Last-subgoal and subgoal-history memory blocks use these helpers.
