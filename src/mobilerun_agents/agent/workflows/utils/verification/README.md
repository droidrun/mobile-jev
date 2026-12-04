# Private verification feedback

**Purpose:** Expose private feedback to the next selector call only.

**What belongs here / what doesn't:** Ephemeral prompt feedback belongs here; data saved to state or recorded evidence does not.

**Contents:** `feedback.py` reads the run's usual memory and appends feedback to the returned messages.

**Examples:** `VerificationPrompt.for_selection(memory, feedback)` prepares one turn's view of memory.

**Depends on / used by:** The agent workflow uses this LlamaIndex memory adapter.
