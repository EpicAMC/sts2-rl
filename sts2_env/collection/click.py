"""Map a web or CLI combat dict back to the ``CombatAction`` it was built from.

``select_player`` and every non-combat dict stay unmapped. Those clicks are
not combat decisions.
"""

from __future__ import annotations

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    UsePotion,
)
from sts2_env.agents.decision import CombatDecision
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature

LOGGED_COMBAT_ACTIONS = frozenset({
    "play_card",
    "end_turn",
    "use_potion",
    "choose",
    "confirm_choice",
})


def is_logged_combat_action(action: dict) -> bool:
    return action.get("action") in LOGGED_COMBAT_ACTIONS


def combat_action_from_click(
    decision: CombatDecision,
    clicked: dict,
    combat: CombatState,
) -> CombatAction | None:
    """Return the legal action this dict executes, or None when it is not one."""

    kind = clicked.get("action")
    if kind == "end_turn":
        return _first(decision, EndTurn)
    if kind == "confirm_choice":
        return _first(decision, ConfirmSelection)
    if kind == "choose":
        index = clicked.get("index")
        for row in decision.legal_actions:
            action = row.action
            if (
                isinstance(action, SelectCards)
                and row.zone_index == index
                and len(action.card_refs) == 1
            ):
                return action
        return None
    if kind == "play_card":
        return _match_zone(
            decision,
            PlayCard,
            clicked.get("hand_index"),
            clicked.get("target_index"),
            combat,
            _owner_for_click(combat, clicked),
        )
    if kind == "use_potion":
        return _match_zone(
            decision,
            UsePotion,
            clicked.get("slot_index"),
            clicked.get("target_index"),
            combat,
            _owner_for_click(combat, clicked),
        )
    return None


def _first(decision: CombatDecision, kind: type) -> CombatAction | None:
    for row in decision.legal_actions:
        if isinstance(row.action, kind):
            return row.action
    return None


def _owner_for_click(combat: CombatState, clicked: dict) -> Creature:
    player_id = clicked.get("player_id")
    if player_id is None:
        return combat.primary_player
    for state in combat.combat_player_states:
        if state.player_state.player_id == player_id:
            return state.creature
    return combat.primary_player


def _match_zone(
    decision: CombatDecision,
    kind: type,
    zone_index: int | None,
    target_index: int | None,
    combat: CombatState,
    owner: Creature,
) -> CombatAction | None:
    from sts2_env.run.run_manager import _dict_target

    for row in decision.legal_actions:
        action = row.action
        if not isinstance(action, kind) or row.zone_index != zone_index:
            continue
        resolved = _dict_target(combat, owner, getattr(action, "target_ref", None))
        resolved_index = None if resolved is None else resolved[0]
        if resolved_index == target_index:
            return action
    return None
