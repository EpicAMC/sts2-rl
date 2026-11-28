"""Heuristic combat agents for dataset generation.

Each agent implements ``CombatAgent.act`` and reads only a ``CombatDecision``,
so the same object can play a simulator fight or a bridge snapshot.
"""

from agents.minimum_overblock_agent import MinimumOverblockAgent
from agents.minimum_underblock_agent import MinimumUnderblockAgent

__all__ = ["MinimumOverblockAgent", "MinimumUnderblockAgent"]
