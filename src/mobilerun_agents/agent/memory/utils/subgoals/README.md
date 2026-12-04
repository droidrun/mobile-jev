# Subgoal rendering

**Purpose:** Label a typed subgoal outcome consistently.

**What belongs here / what doesn't:** Status labels belong here; rendering a whole memory block does not.

**Contents:** `status.py` maps a `TerminalStatus` to a short label.

**Examples:** `status_label(status)` returns `Succeeded` for a successful subgoal.

**Depends on / used by:** Uses workflow state and serves the last-subgoal and subgoal-history blocks.
