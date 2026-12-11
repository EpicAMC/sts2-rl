"""Greedy combat agent that refuses a defensive action when most of it is wasted.

Each ``act`` call returns one action. The caller applies it and calls ``act``
again. Block and damage are scored from the current view.

Ending the fight comes first. A short search of the remaining plays and
potions asks whether this turn can drop every enemy to 0 HP. The first step
of such a line is always played, and that step aims at the lowest-HP enemy
when a line from that enemy exists.

Defensive step: among plays and potions with defensive output, take the one
with the highest block efficiency. Block efficiency is prevented damage per
energy, and a zero-cost action uses the prevented damage itself. Killing an
enemy counts as block equal to the attack that enemy will no longer play.
Targeted plays aim at the lowest-HP enemy. Play the chosen action when the
damage it prevents is more than half of its defensive output (block, the
attack damage a kill or debuff removes, and defensive value of cards it
directly creates). When that action would waste at least half of its output,
leave it unplayed while a damaging play is still legal.

Offensive step: play the legal action with the highest damage efficiency.
Damage includes the hit, poison that would land, cards the action adds to
hand, and a power's estimate, each valued once against the current fight. A
power that pays off when cards are played counts as half the extra block or
damage those cards still in the deck would gain. A power that pays off each
turn counts as its block or damage times the turns the current damage rate
needs to finish the enemies' HP. Targeted plays aim at the lowest-HP enemy.
When nothing deals damage and the current attacks would still remove HP,
play block until that HP loss is fully prevented, including a play that
blocks more than the remaining hit. End the turn when the hit is covered or
no defensive play still reduces it.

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
    select_overblock,
    validate_randomness_coefficient,
)


class MinimumOverblockAgent:
    """Skip a half-wasted block while a damaging play remains.

    Once no play or potion deals damage, block until the incoming hit is
    fully prevented.
    """

    def __init__(
        self,
        randomness_coefficient: float = 0.0,
        rng: random.Random | None = None,
    ) -> None:
        self.randomness_coefficient = validate_randomness_coefficient(randomness_coefficient)
        self._rng = rng if rng is not None else random.Random()

    def act(self, decision: CombatDecision) -> CombatAction:
        chosen = select_overblock(decision)
        return apply_random_replacement(
            chosen,
            decision,
            self.randomness_coefficient,
            self._rng,
        )
