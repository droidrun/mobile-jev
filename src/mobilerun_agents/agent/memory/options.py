from pydantic import PositiveInt

from mobilerun_agents.config.user_config import Section


class HistoryOptions(Section):
    steps: PositiveInt = 5


class LastStepOptions(Section):
    screenshot: bool = False


class SubgoalHistoryOptions(Section):
    subgoals: PositiveInt = 5
