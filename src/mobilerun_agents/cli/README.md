# cli/

**Purpose:** Register agent commands in the shared Mobilerun CLI.

**What belongs here / what doesn't:** Agent command adapters belong here; device operations and shared CLI rendering belong in base Mobilerun.

**Contents:**

- `__init__.py` — Package marker.
- [`agent/`](agent/README.md) — Provider credentials, named model profiles and setups, runs and cloud tasks.
- [`macro_agent/`](macro_agent/README.md) — Macro replay with agent handoff.

**Examples:**

```sh
mobilerun agent profiles add local --provider ollama --model llama3.2:3b
mobilerun agent run "Open Settings" emulator-5554 --steps 10
mobilerun macro list
mobilerun macro-agent replay my-macro emulator-5554
```

Agent runs may incur LLM charges. Cloud tasks and devices cost money.

**Depends on / used by:** Uses agent workflows through the runner and base CLI primitives. The shared CLI registers these commands.
