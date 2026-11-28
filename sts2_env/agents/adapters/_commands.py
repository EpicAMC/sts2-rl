"""Implementation detail of the simulator and bridge adapters (invariant I11).

Policies do not import this module. ``SimulatorCommand`` is not a public type
and is not part of a decision record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    SkipSelection,
    UsePotion,
)
from sts2_env.agents.view import CombatView, CreatureView, PotionView
from sts2_env.core.combat import CombatState


@dataclass(frozen=True, slots=True)
class SimulatorCommand:
    op: Literal["play_card", "use_potion", "end_turn", "select_cards", "confirm", "skip"]
    hand_index: int | None = None
    target_index: int | None = None
    slot: int | None = None
    choice_indexes: tuple[int, ...] = ()


def simulator_command(combat: CombatState, action: CombatAction) -> SimulatorCommand | None:
    """Resolve refs against the piles that exist now. A moved card gets a new index."""

    if isinstance(action, EndTurn):
        return SimulatorCommand(op="end_turn")
    if isinstance(action, ConfirmSelection):
        return SimulatorCommand(op="confirm")
    if isinstance(action, SkipSelection):
        return SimulatorCommand(op="skip")
    if isinstance(action, PlayCard):
        found = _find_hand_card(combat, action.card_ref)
        if found is None:
            return None
        _state, hand_index, _card = found
        target_index = None
        if action.target_ref is not None:
            target_index = _target_index(combat, _state.creature, action.target_ref)
            if target_index is None:
                return None
        return SimulatorCommand(op="play_card", hand_index=hand_index, target_index=target_index)
    if isinstance(action, UsePotion):
        slot = _potion_slot(combat, action.potion_ref)
        if slot is None:
            return None
        target_index = None
        if action.target_ref is not None:
            target_index = _enemy_index(combat, action.target_ref)
            if target_index is None:
                return None
        return SimulatorCommand(op="use_potion", slot=slot, target_index=target_index)
    if isinstance(action, SelectCards):
        indexes = _choice_indexes(combat, action.card_refs)
        if indexes is None:
            return None
        return SimulatorCommand(op="select_cards", choice_indexes=indexes)
    return None


def bridge_wire(view: CombatView, action: CombatAction) -> dict[str, object]:
    """The dict ``STS2GameClient`` already sends. Potions are not ``card_index >= 10``."""

    if isinstance(action, EndTurn):
        return {"action": "end_turn"}
    if isinstance(action, SkipSelection):
        return {"action": "skip"}
    if isinstance(action, ConfirmSelection):
        if view.choice is not None and view.choice.can_skip and not view.choice.selected:
            return {"action": "skip"}
        raise ValueError("bridge card_select has no separate confirm step")
    if isinstance(action, PlayCard):
        card_index = _view_zone(view.hand, action.card_ref)
        if card_index is None:
            raise ValueError(f"card ref {action.card_ref} is not in the bridge hand")
        target_index = -1
        if action.target_ref is not None:
            found = _view_zone(view.enemies, action.target_ref)
            if found is None:
                found = _view_zone(view.allies, action.target_ref)
            if found is None:
                raise ValueError(f"target ref {action.target_ref} is not in the bridge snapshot")
            target_index = found
        return {"action": "play", "card_index": card_index, "target_index": target_index}
    if isinstance(action, UsePotion):
        potion = _view_potion(view, action.potion_ref)
        if potion is None:
            raise ValueError(f"potion ref {action.potion_ref} is not on the belt")
        target_index = -1
        if action.target_ref is not None:
            found = _view_zone(view.enemies, action.target_ref)
            if found is None:
                raise ValueError(f"target ref {action.target_ref} is not in the bridge snapshot")
            target_index = found
        return {"action": "potion", "slot": potion.slot, "target_index": target_index}
    if isinstance(action, SelectCards):
        if view.choice is None:
            raise ValueError("select_cards requires an open card menu")
        indexes = [_view_zone(view.choice.cards, ref) for ref in action.card_refs]
        if any(index is None for index in indexes):
            raise ValueError("a selected card ref is not in the open menu")
        ordered = sorted(index for index in indexes if index is not None)
        if len(ordered) == 1:
            return {"action": "choose", "index": ordered[0]}
        return {"action": "choose", "indexes": ordered}
    raise TypeError(f"unknown combat action {action!r}")


def _parse_sim_card(ref: str) -> int | None:
    prefix = "sim:card:"
    if not ref.startswith(prefix):
        return None
    try:
        return int(ref[len(prefix):])
    except ValueError:
        return None


def _find_hand_card(combat: CombatState, ref: str):
    instance_id = _parse_sim_card(ref)
    if instance_id is None:
        return None
    for state in combat.combat_player_states:
        for index, card in enumerate(state.hand):
            if card.instance_id == instance_id:
                return state, index, card
    return None


def _enemy_index(combat: CombatState, ref: str) -> int | None:
    prefix = "sim:enemy:"
    if not ref.startswith(prefix):
        return None
    try:
        combat_id = int(ref[len(prefix):])
    except ValueError:
        return None
    for index, enemy in enumerate(combat.enemies):
        if enemy.combat_id == combat_id:
            return index
    return None


def _target_index(combat: CombatState, owner, ref: str) -> int | None:
    enemy_index = _enemy_index(combat, ref)
    if enemy_index is not None:
        return enemy_index
    prefix = "sim:player:"
    if not ref.startswith(prefix):
        return None
    try:
        player_id = int(ref[len(prefix):])
    except ValueError:
        return None
    for index, ally in enumerate(combat.get_player_allies_of(owner)):
        state = combat.combat_player_state_for(ally)
        if state is not None and state.player_state.player_id == player_id:
            return index
    return None


def _potion_slot(combat: CombatState, ref: str) -> int | None:
    parts = ref.split(":", 3)
    if len(parts) != 4 or parts[0] != "sim" or parts[1] != "potion":
        return None
    try:
        slot = int(parts[2])
    except ValueError:
        return None
    potion_id = parts[3]
    for state in combat.combat_player_states:
        if slot < 0 or slot >= len(state.potions):
            continue
        potion = state.potions[slot]
        if potion is not None and potion.potion_id == potion_id:
            return slot
    return None


def _choice_indexes(combat: CombatState, refs: tuple[str, ...]) -> tuple[int, ...] | None:
    choice = combat.pending_choice
    if choice is None:
        return None
    by_id = {option.card.instance_id: index for index, option in enumerate(choice.options)}
    indexes: list[int] = []
    for ref in refs:
        instance_id = _parse_sim_card(ref)
        if instance_id is None or instance_id not in by_id:
            return None
        indexes.append(by_id[instance_id])
    return tuple(sorted(indexes))


def _view_zone(creatures: tuple[CreatureView, ...] | tuple, ref: str) -> int | None:
    for creature in creatures:
        if creature.ref == ref:
            return creature.zone_index
    return None


def _view_potion(view: CombatView, ref: str) -> PotionView | None:
    for potion in view.potions:
        if potion.ref == ref:
            return potion
    return None
