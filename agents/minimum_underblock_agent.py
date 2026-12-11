"""Greedy combat agent that blocks incoming damage before it spends on attacks.

Each ``act`` call returns one action. The caller applies it and calls ``act``
again. Block and damage are scored from the current view.

Ending the fight comes first. A short search of the remaining plays and
potions asks whether this turn can drop every enemy to 0 HP. The first step
of such a line is always played, and that step aims at the lowest-HP enemy
when a line from that enemy exists.

Defensive step: play the legal action with the highest block efficiency that
still prevents damage. Block efficiency is prevented damage per energy. A
zero-cost action uses the prevented damage itself. Killing an enemy counts as
block equal to the attack that enemy will no longer play. A power that pays
off when cards are played counts as half the extra block those cards still in
the deck would gain, and a power that pays off each turn counts as its block
times the turns the current damage rate needs to finish the enemies' HP.
That estimate stays after the current hit is covered, so the power is still
played. A block card is not. Targeted plays aim at the lowest-HP enemy. Stop
when no defensive action still reduces damage, or the host offers no further
defensive play the remaining energy can afford.

Offensive step: play the legal action with the highest damage efficiency.
Damage includes the hit, poison that would land, cards the action adds to
hand, and the same power estimate as damage. Targeted plays aim at the
lowest-HP enemy. When nothing deals damage, end the turn.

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
