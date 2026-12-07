# Workflow steps

**Purpose:** Observe the current device, choose and execute actions, then return a result.

**What belongs here / what doesn't:** Coordinate observations, selection repair, action dispatch and screenshot capture here. Never retry a device action after it may have executed. Core owns device-action recording; operators own persisted reasoning and macro export.

**Contents:**

- `__init__.py` — package entry.
- `agent.py` — observe, select, act and finish.
- `planning.py` — observe, plan the next subgoal or finish, and execute a child `AgentWorkflow`. The event stream reports planner observations and each subgoal as it starts and finishes.
- `resources.py` — nonserializable run resources.
- `core/` — shared state and result models.
- [`utils/`](utils/README.md) — workflow helpers, including one-turn verification feedback.

**Examples:** `await AgentOperator().do(device, goal)` runs the observation/action loop on the exact core `AsyncDevice` supplied by the caller.

An Unfinished outcome ends the agent run without retrying selection or executing a tool. It keeps the internal `reason="abstained"`. Invalid responses still use selection repair. In a planning run, the executor hands the unfinished subgoal back to the planner, which can re-plan within the remaining step budget.

Installed plugins implement the base `Operator` and are loaded by [`ExternalOperator`](../operators/README.md), outside the workflow layer.

The operator resolves the step budget from `do(max_steps=...)` or `config.agent.max_steps`. `AgentState.max_steps` holds the live budget.

`PlanningOperator` starts `PlanningWorkflow` with `config.agent.planning_max_steps` as the total step budget, unless `do(max_steps=...)` overrides it. Each planner turn and executor action costs one step. The planner observes at the start and after each subgoal without spending a step. A `Plan` replaces the remaining plan, then starts a child `AgentWorkflow` for its first subgoal. The child's budget is capped by `config.agent.planning.subgoal_steps` and the remaining total minus one. The last step is reserved for the planner to call `complete` and explain what blocked it if the goal is unfinished. Only a planner's `Finish` can complete the overall goal with a typed result.

`ctx.store` keeps the goal, notes and action records. `SessionResource` supplies the exact device, its live screen view, registry, recorder, and shared redactor. `MemoryResource` supplies workflow-local memory. A planning child gets fresh step memory and shares the caller's session, without taking ownership of recording. Selectors read the current snapshot from context. Declared sensitive arguments are masked in action records and selection events, not in the call sent to the device.

`StepSnapshot` is the data-only projection of the live framework screen. After sensitive input, it keeps indices and geometry usable in the running session but masks UI content and omits that geometry from serialized evidence. `ActionRecord` holds the model-visible call and its `before` snapshot for memory and guards. `Acted.step_ids` links each tool to the framework records produced by that call, including inherited child tasks but not unrelated concurrent tasks. A call can link to zero or more rows, and planner offsets never change those links. Macros are built from the action journal, not workflow state.

Observations and bookkeeping reads do not enter the journal. SMS and mailbox verification results are shown to the next selector only; they are not stored in action history. Typing a known code records a masked literal, not a replayable secret.

Model and verification images stay in run-local memory, outside workflow state and traces. Only a framework `ScreenRecording` writes screen files; its PNGs are unredacted, including on sensitive screens. `ActionRecording` is the default. To use a caller-owned recording, enter it first and pass it as `recorder=` to the operator. It must use the same exact device; the operator does not install a second pair of hooks or finish the caller's recording. Use `record=False` or a surrounding `recording_scope(enabled=False)` to suppress recording, including on an explicitly borrowed recorder. Sensitive values and taint last for the session, not for the device handle's lifetime.

**Depends on / used by:** Workflows use services and core state. `AgentOperator` consumes the ordered event stream for reasoning evidence, logs and analytics.

The [progress guard](../progress/README.md) stops the workflow on the step limit, on five consecutive calls with the same tool, target and other arguments (`stuck_fail_after`), or on five consecutive unchanged steps. Repeated targets count even when the screen changes. Unknown comparisons break the unchanged streak. The cycle guard counts visits to the same screen, not consecutive observations of it; discovering a new screen resets its streak.

The default `progress` block warns at three matching calls (`repeat_warn_after`) without changing which tools can be selected. Warnings appear between selection turns, not inside a parallel tool batch. Five identical taps in one batch can stop the run before the selector sees a warning.

The planning workflow reads each child's final state and result directly, then refreshes the live screen and device context. After a step limit, stuck guard, or cycle, the next planner request gets the reason, recent thoughts and action results, screen visits, and observed blockers.
