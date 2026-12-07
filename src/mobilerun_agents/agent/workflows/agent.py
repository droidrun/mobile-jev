"""Observe, select, execute and finish one agent invocation."""

from contextlib import AbstractContextManager, nullcontext
from typing import Any

from llama_index.core.tools import ToolSelection
from mobilerun.core.runs import recording_scope
from mobilerun_core import Action
from pydantic import BaseModel, ValidationError
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from mobilerun_agents.agent.action_selector.base import ActionSelector, Selection
from mobilerun_agents.agent.action_selector.llm.calls import InvalidResponse
from mobilerun_agents.agent.events import Acted, Finished, Observed, Repaired, Selected
from mobilerun_agents.agent.memory.utils.storage.privacy import scrub_chat_history
from mobilerun_agents.agent.tools.atomic.scope import action_scope
from mobilerun_agents.agent.tools.helpers.errors import tool_error_summary
from mobilerun_agents.agent.tools.models.results import ActionResult, Completion
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.config.user_config import AgentConfig

from .core.privacy import mask_value
from .core.state import ActionRecord, AgentState, Outcome, TerminalStatus
from .guards import check
from .resources import MemoryResource, SessionResource, screen_location
from .utils.verification.feedback import VerificationPrompt


class Begin(StartEvent):
    goal: str
    max_steps: int | None = None


class Observe(Event):
    pass


class Select(Event):
    thoughts: tuple[str, ...] = ()


class Act(Event):
    calls: list[ToolSelection]
    thought: str | None


class Done(Event):
    outcome: Outcome


class AgentWorkflow(Workflow):
    def __init__(
        self,
        selector: ActionSelector,
        config: AgentConfig | None = None,
        output: type[BaseModel] | None = None,
        registry: ToolRegistry | None = None,
        **options: Any,
    ) -> None:
        self.selector = selector
        self.config = config or AgentConfig()
        self.output = output
        self.registry = registry
        options.setdefault("timeout", self.config.workflow_timeout)
        super().__init__(**options)

    def _invalid_selection(self, selection: Selection, registry: ToolRegistry) -> str | None:
        if not selection.calls:
            return "No tool selected; choose an available tool."
        if not self.config.parallel_tools and len(selection.calls) != 1:
            return "Call exactly one tool."
        for call in selection.calls:
            if reason := registry.validate(call):
                return reason
        return None

    @step
    async def observe(
        self,
        ctx: Context[AgentState],
        ev: Begin | Observe,
        session: SessionResource,
    ) -> Select | Done:
        match ev:
            case Begin(goal=goal, max_steps=max_steps):
                await ctx.store.set_state(
                    AgentState(
                        goal=session.redactor.redact(goal),
                        max_steps=self.config.max_steps if max_steps is None else max_steps,
                    )
                )
        with recording_scope(enabled=False):
            match ev:
                case Observe() if self.config.settle_delay:
                    await session.device.wait(self.config.settle_delay)
            snapshot = await session.observe()
        async with ctx.store.edit_state() as state:
            number = state.step_count
            for record in reversed(state.actions):
                if record.step != number:
                    break
                record.screen_changed = record.before.compare(snapshot)
            state.current = snapshot
            state.retry_with_delegate = False
            stopped = check(state, self.config)
        if stopped is not None:
            return Done(
                outcome=Outcome(status=TerminalStatus(success=False, reason=stopped.reason))
            )
        package, activity = screen_location(snapshot)
        ctx.write_event_to_stream(
            Observed(
                step=number + 1,
                package=package,
                activity=activity,
            )
        )
        return Select()

    @step
    async def select(
        self,
        ctx: Context[AgentState],
        ev: Select,
        memory: MemoryResource,
        session: SessionResource,
    ) -> Select | Act | Done:
        registry = self.registry if self.registry is not None else session.registry
        limit = (
            self.selector.memory_token_limit if isinstance(self.selector, ActionSelector) else None
        )
        if limit is not None:
            memory.token_limit = min(memory.token_limit, limit)
        try:
            await scrub_chat_history(memory, registry.redactor)
            feedback = registry.take_verification_feedback()
            prompt = VerificationPrompt.for_selection(memory, feedback) if feedback else memory
            try:
                with recording_scope(enabled=False):
                    selection = await self.selector.select(ctx, session.device, prompt, registry)
            finally:
                feedback.clear()
            if selection.abstained:
                abstention = selection.jev_abstention
                if abstention is not None:
                    redact = session.redactor.redact
                    abstention = abstention.model_copy(
                        update={
                            "choice": redact(abstention.choice),
                            "choices": redact(abstention.choices),
                            "thought": (
                                redact(abstention.thought)
                                if abstention.thought is not None
                                else None
                            ),
                        }
                    )
                if abstention is None:
                    message = "Unfinished: the selector took no action."
                elif abstention.choice == "abstain":
                    message = (
                        "Unfinished: the decision model handed the subgoal back without acting "
                        "(it chose 'unfinished')."
                    )
                else:
                    if (
                        abstention.confidence is not None
                        and abstention.confidence < abstention.cutoff
                    ):
                        score = f"confidence {abstention.confidence}"
                    else:
                        score = f"target confidence {abstention.target_confidence}"
                    message = (
                        f"Unfinished: the decision model's best choice ({abstention.choice}, {score}) "
                        f"was below the cutoff {abstention.cutoff}, so no action was taken."
                    )
                return Done(
                    outcome=Outcome(
                        status=TerminalStatus(
                            success=False,
                            message=message,
                            reason="abstained",
                            jev_abstention=abstention,
                        )
                    )
                )
            reason = self._invalid_selection(selection, registry)
        except InvalidResponse as error:
            selection = Selection()
            reason = session.redactor.redact(str(error))
        safe_calls, safe_thought = registry.redact_selection(selection.calls, selection.thought)
        thoughts = (*ev.thoughts, safe_thought) if safe_thought else ev.thoughts
        state = await ctx.store.get_state()
        number = state.step_count + 1
        if reason is None:
            if (turn := selection.chat_turn) is not None:
                # LlamaIndex retains a single oversized turn by design. Don't
                # admit one when the model has a known context limit.
                if (
                    limit is None
                    or sum(len(memory.tokenizer_fn(message.content or "")) for message in turn)
                    <= memory.token_limit * memory.chat_history_token_ratio
                ):
                    await memory.aput_messages(list(turn))
            ctx.write_event_to_stream(
                Selected(
                    step=number,
                    calls=safe_calls,
                    thought=safe_thought,
                    confidence=selection.confidence,
                )
            )
            return Act(calls=selection.calls, thought="\n".join(thoughts) or None)

        async with ctx.store.edit_state() as state:
            state.repairs += 1
            attempt = state.repairs
            spent = attempt > self.config.decision.max_response_repair_attempts
            state.repair = None if spent else reason
        ctx.write_event_to_stream(Repaired(step=number, attempt=attempt, reason=reason))
        if spent:
            return Done(
                outcome=Outcome(
                    status=TerminalStatus(success=False, message=reason, reason="repair_attempts")
                )
            )
        return Select(thoughts=thoughts)

    @step
    async def act(
        self,
        ctx: Context[AgentState],
        ev: Act,
        session: SessionResource,
    ) -> Observe | Done:
        state = await ctx.store.get_state()
        before = state.current
        assert before is not None
        number = state.step_count + 1
        registry = self.registry if self.registry is not None else session.registry
        rec = session.recorder
        outcome = None
        output_rejections = sum(
            record.action.name == "complete" and not record.ok for record in state.actions
        )
        try:
            for call in ev.calls:
                steps: AbstractContextManager[list[int]] = (
                    rec.collect_steps() if rec is not None else nullcontext([])
                )
                step_ids: list[int] = []
                try:
                    with steps as step_ids:
                        raw = await registry.execute(call, ctx)
                    match raw:
                        case Completion(success=success, message=message, output=output):
                            outcome = Outcome.completed(success, message, output, self.output)
                            feedback = ActionResult(success, message or "")
                        case ActionResult():
                            feedback = raw
                        case _:
                            feedback = ActionResult(True, str(raw))
                except ValidationError as error:
                    schema = self.output if call.tool_name == "complete" else None
                    feedback = ActionResult(False, tool_error_summary(error, schema))
                except Exception as error:
                    feedback = ActionResult(False, tool_error_summary(error))
                # Tool execution can have learned a secret echoed by the model.
                (safe_call,), safe_thought = registry.redact_selection([call], ev.thought)
                resolved = registry.resolve(safe_call)
                summary = str(mask_value(feedback.summary, session.redactor))
                record = ActionRecord(
                    step=number,
                    action=Action(
                        resolved.tool_name,
                        resolved.tool_kwargs,
                        action_scope(registry.by_name.get(call.tool_name)),
                    ),
                    call_id=resolved.tool_id,
                    ok=feedback.success,
                    summary=summary,
                    thought=safe_thought,
                    before=before,
                )
                async with ctx.store.edit_state() as state:
                    state.actions.append(record)
                ctx.write_event_to_stream(Acted(action=record, step_ids=step_ids))
                if outcome is None and call.tool_name == "complete" and not record.ok:
                    output_rejections += 1
                    if output_rejections >= self.config.max_output_validation_attempts:
                        outcome = Outcome(
                            status=TerminalStatus(
                                success=False, message=summary, reason="output_attempts"
                            )
                        )
                if outcome is not None:
                    break
        finally:
            async with ctx.store.edit_state() as state:
                state.repairs = 0
                state.repair = None

        return Done(outcome=outcome) if outcome is not None else Observe()

    @step
    async def finish(
        self, ctx: Context[AgentState], ev: Done, session: SessionResource
    ) -> StopEvent:
        outcome = ev.outcome.redacted(session.redactor)
        async with ctx.store.edit_state() as state:
            state.outcome = outcome.status
        ctx.write_event_to_stream(Finished(steps=state.step_count))
        return StopEvent(result=outcome)
