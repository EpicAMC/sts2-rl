"""Greedy combat agent that blocks incoming damage before it spends on attacks.

Each ``act`` call looks at the current decision only. The caller applies the
returned action and calls ``act`` again. There is no turn plan.

Defensive step: while the current attacks would still remove HP, and a play or
potion would prevent some of that HP loss, play the one with the highest block
efficiency. Block efficiency is prevented damage per energy. A zero-cost action
uses the prevented damage itself. Stop when incoming damage is fully prevented,
no defensive action still reduces it, or the host offers no further defensive
play the remaining energy can afford.

Offensive step: play the legal action with the highest damage efficiency.
Damage includes the hit, poison that would land, and cards the action adds to
hand, each valued once against the current fight. When nothing deals damage,
end the turn.

``randomness_coefficient`` is the chance that the chosen action is replaced by
a uniform draw from the host's legal rows, including End Turn when it is legal.
Zero leaves the draw unused.
"""

from __future__ import annotations

import random

from sts2_env.agents.actions import CombatAction
from sts2_env.agents.decision import CombatDecision

from agents.valuation import (
    apply_random_replacement,
    select_underblock,
    validate_randomness_coefficient,
)


class MinimumUnderblockAgent:
    """Prevent incoming damage before spending energy on attacks."""

    def __init__(
        self,
        randomness_coefficient: float = 0.0,
        rng: random.Random | None = None,
    ) -> None:
        self.randomness_coefficient = validate_randomness_coefficient(randomness_coefficient)
        self._rng = rng if rng is not None else random.Random()

    def act(self, decision: CombatDecision) -> CombatAction:
        chosen = select_underblock(decision)
        return apply_random_replacement(
            chosen,
            decision,
            self.randomness_coefficient,
            self._rng,
        )
