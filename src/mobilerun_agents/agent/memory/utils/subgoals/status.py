"""Text labels for recorded subgoal outcomes."""

from mobilerun_agents.agent.workflows.core.state import TerminalStatus


def status_label(status: TerminalStatus) -> str:
    if status.success:
        return "Succeeded"
    return "Unfinished" if status.reason == "abstained" else "Failed"
