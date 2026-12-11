# Macro-agent CLI

**Purpose:** Run macro replay with agent recovery from the command line.

**What belongs here / what doesn't:** Click commands and model selection belong here. The framework owns device selection and macro replay.

**Contents:** `__init__.py` exports the group, `group.py` registers `macro-agent`, and `replay.py` adds model selection and scoped recovery.

**Examples:**

```sh
mobilerun macro-agent replay my-macro DEVICE --dry-run
```

Without `--dry-run`, a recovery may call an LLM and incur provider charges.

**Depends on / used by:** Uses the framework's replay command and [macro recovery](../../macro_agent/README.md) from this add-on.
