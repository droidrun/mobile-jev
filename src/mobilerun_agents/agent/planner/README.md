# Planning

**Purpose:** Decide the next subgoals or finish the overall run.

**What belongs here / what doesn't:** Planners receive an agent-owned `TurnContext[PlanningState]` and `PromptMemory[PlanningState]` and return a `Plan`, `Finish`, or `SelectedCall`. They do not execute actions or write workflow state. `LlamaIndexPlanner` requires a `set_plan`, `complete`, or configured memory-tool call. It sends system instructions, memory, then a step message with the full current UI and device context. Vision-capable models also get the current screenshot if available.

The workflow passes the live screen to `with_screen` for one turn. The base hook ignores it, so existing custom planners need no changes. Custom planners can override `wants_screenshot` to skip the default capture. `LlamaIndexPlanner` skips it for text-only models; vision images are sent only in the step message, never kept in workflow state or memory.

`memory.planner.blocks` defaults to setup, goal, the last subgoal, and older subgoal history. The latest subgoal includes the before and after app/activity, failure evidence, and any raw Jev abstention data. Older entries are capped by `memory.planner.options.subgoal_history.subgoals` (default 5) and dropped oldest first under token pressure. The planner stores no chat history; `await memory.read(ctx)` renders from live workflow state.

Planner turns and executor actions each use one step from the same budget. If only one step remains when the planner is called, it must call `complete` and report any blocker instead of setting another plan.

`set_plan` can include findings from the current screen, such as a shop's price. The workflow keeps them alongside child notes for later planner turns and shows them in `goal` by default. Add `notes` to `memory.planner.blocks` to show them separately and enable `note(text)`. A planner memory-tool call consumes one turn and is unavailable on the final turn. Planner notes are not passed to the executor.

**Contents:**

- `__init__.py` — planner interfaces and exports.
- `base.py` — `Planner`; decision records live in [agent models](../models/README.md).
- `llama_index.py` — LlamaIndex tool calls, validation and repair.

**Examples:** `PlanningOperator(planner=LlamaIndexPlanner(llm), executor=selector)`.

**Depends on / used by:** `PlanningWorkflow` calls the planner and applies its decision. The LlamaIndex implementation uses the shared chat and tool-parsing helpers.
