"""Agent contract. ``act`` is the whole interface."""

from __future__ import annotations

from typing import Protocol

from sts2_env.agents.actions import CombatAction
from sts2_env.agents.decision import CombatDecision


class CombatAgent(Protocol):
    def act(self, decision: CombatDecision) -> CombatAction: ...
