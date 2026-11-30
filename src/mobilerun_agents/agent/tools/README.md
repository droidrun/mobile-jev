# Agent tools

**Purpose:** Expose selected native operations, compiled extension tools, and run-local
`@tool` functions to the model.

**What belongs here / what doesn't:** Tool schemas, validation and dispatch belong
here. The registry borrows the run's `AsyncDevice`; it does not attach extensions
to the phone or close the phone.

**Contents:**

| File | Responsibility |
| --- | --- |
| `__init__.py` | Public tool declarations, results, and registry type. |
| [`declarations/`](declarations/README.md) | Run-local `@tool` and typed completion. |
| [`models/`](models/README.md) | Tool metadata and results. |
| [`projections/`](projections/README.md) | Native allow-list, argument validation and LlamaIndex adapters. |
| `registry.py` | Construct a run catalog with `ToolRegistry.from_tools()`; dispatch calls and scope verification results. |
| [`utils/`](utils/README.md) | Schema, aliases and sensitive argument helpers. |
| `atomic/` | Finite selector choices for native and run-local tools. The registry compiles framework atomics. |
| `helpers/` | Coordinate validation, screen labels, and safe error rendering. |

- `registry.tools(exclude={"example.tool"})` accepts a model alias or canonical name;
  a canonical parent excludes every atomic alias. `registry.resolve(selection)` gives
  the workflow trace its canonical identity. Dispatch still accepts the offered alias.
  Trace and event copies mask sensitive values in call IDs without changing dispatch IDs.
- Native verbs are explicitly listed and checked with `device.supports()`. Indexed taps
  require the active screen projection and core revalidation. `list_apps` lists user
  apps by default; pass `include_system: true` to include system apps. No app
  installation, file changes, provisioning, or other paid or destructive native
  operations are offered.
- `@tool` injects parameters annotated `Context` or `AsyncDevice` instead of exposing
  them in the schema. Framework tools use their own public schemas and `Tool.invoke()`.
  Mailbox and phone-number outbound `send` methods are reserved for the host, not
  the model. Unrelated extensions can expose a `send` tool.
  The registry compiles tools from the same extension instances it checks.
  A bound vault must use the agent's exact device handle. Unbound vaults still
  provide metadata, but typing fails because no device is bound.
- A borrowed recorder must use the same phone and run redactor. Extension calls group
  their core actions. Canonical calls keep their validated input keys (including wire
  aliases) and mask sensitive arguments. Replayable atomic aliases record the canonical
  name and masked bindings with their input keys; aliases with opaque or sensitive
  bindings remain audit-only.
  Native operations go straight through core hooks. The fresh codes
  returned by `take_verification_feedback()` are only for the next selector and must not
  enter workflow state or records.
- For tests, pass `native_names={"tap"}` or `native_names=()` to narrow the native
  allow-list without swapping in a fake registry. Completion remains available.

**Examples:**

Give the agent a run-local tool. Running the operator can use LLM tokens.

```python
from mobilerun_agents import AgentOperator
from mobilerun_agents.agent.tools import ActionResult, tool

@tool
async def warehouse_label(aisle: int) -> ActionResult:
    """Return the printed warehouse label for an aisle number."""
    return ActionResult(success=True, summary=f"Aisle {aisle:02d}")

operator = AgentOperator(tools=(warehouse_label,))
result = await operator.do(device, "Find the shelf marked with the label for aisle 4")
```

**Depends on / used by:** Uses the core device and framework extension contracts.
See the [workflow guide](../workflows/README.md) and the
[selector guide](../action_selector/README.md) for dispatch and selection.
