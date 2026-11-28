"""Simulator rollout for agents that are not a Gymnasium env.

``play_combat`` is the loop ranking, imitation, and transformer trainers call.
It does not build ``STS2CombatEnv`` and it does not score a reward. Reward
stays with the trainer.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from sts2_env.agents.adapters import apply, decision_from_combat
from sts2_env.agents.protocol import CombatAgent
from sts2_env.agents.record import DecisionRecord, decision_from_dict, decision_to_dict

_DEFAULT_MAX_DECISIONS = 10_000


def play_combat(
    combat: Any,
    agent: CombatAgent,
    *,
    episode_id: str | None = None,
    player_id: int | None = None,
    agent_name: str | None = None,
    record_path: str | Path | None = None,
    max_decisions: int = _DEFAULT_MAX_DECISIONS,
) -> list[DecisionRecord]:
    """Play one fight: ``decision_from_combat``, ``act``, ``apply``.

    Each applied decision is appended as a schema-1 ``DecisionRecord``.
    ``record_path`` also appends those records as JSONL. A missing
    ``episode_id`` is minted, because card instance ids restart across
    episodes and a record cannot omit it. The fight stops when it is over
    or no legal action remains. An illegal ``act`` raises before a line is
    written. Hitting ``max_decisions`` while the fight is still open raises
    after the lines already applied have been written.
    """

    if episode_id is None:
        episode_id = f"sim-{uuid.uuid4().hex}"
    written: list[DecisionRecord] = []
    handle = None
    if record_path is not None:
        path = Path(record_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a", encoding="utf-8")
    try:
        index = 0
        while index < max_decisions:
            decision = decision_from_combat(combat, episode_id=episode_id, player_id=player_id)
            if combat.is_over or not decision.legal_actions:
                break
            chosen = agent.act(decision)
            if not apply(combat, chosen, player_id=player_id):
                raise ValueError(f"combat agent returned an illegal action: {chosen!r}")
            payload = decision_to_dict(
                decision,
                chosen=chosen,
                decision_index=index,
                agent=agent_name,
            )
            if handle is not None:
                handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
                handle.flush()
            written.append(decision_from_dict(payload))
            index += 1
        else:
            decision = decision_from_combat(combat, episode_id=episode_id, player_id=player_id)
            if not (combat.is_over or not decision.legal_actions):
                raise RuntimeError(
                    f"play_combat stopped after {max_decisions} decisions and the fight is still open"
                )
    finally:
        if handle is not None:
            handle.close()
    return written
