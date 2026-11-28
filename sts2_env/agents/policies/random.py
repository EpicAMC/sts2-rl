"""Uniform draw over the host's legal rows."""

from __future__ import annotations

import random

from sts2_env.agents.actions import CombatAction
from sts2_env.agents.decision import CombatDecision


class RandomCombatAgent:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng if rng is not None else random.Random()

    def act(self, decision: CombatDecision) -> CombatAction:
        if not decision.legal_actions:
            raise ValueError("no legal combat actions")
        return self._rng.choice(decision.legal_actions).action
