from .profile import BaseProfile
from .types import Fraction, Vision


class DecisionProfile(BaseProfile):
    _expected_kind = "decision"
    vision: Vision | None = None
    min_confidence: Fraction | None = None
