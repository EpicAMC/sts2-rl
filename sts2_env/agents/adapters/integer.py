"""Map legal combat actions onto the existing 115-wide gym layout.

Actions past hand slot 9, enemy slot 4, or a multi-card selection have no
integer. They stay on the legal list. This module does not apply a play.
"""

from __future__ import annotations

import numpy as np

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    SkipSelection,
    UsePotion,
)
from sts2_env.agents.decision import CombatDecision, LegalAction
from sts2_env.agents.view import CombatView, CreatureView
from sts2_env.core.constants import (
    ACTION_END_TURN,
    ACTION_SPACE_SIZE,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    POTION_ACTION_START,
    POTION_TARGET_OPTIONS,
)

# Checkpoint sidecar name for this 115-wide layout. A new PPO width is a new id.
ACTION_LAYOUT_COMBAT_V1 = "combat_v1"


def mask_from_legal(legal_actions: tuple[LegalAction, ...] | list[LegalAction], state: CombatView) -> np.ndarray:
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
    for row in legal_actions:
        index = index_for_legal(row, state)
        if index is not None:
            mask[index] = 1
    return mask


def index_for_legal(legal: LegalAction, state: CombatView) -> int | None:
    action = legal.action
    if isinstance(action, EndTurn):
        if state.choice is not None:
            return None
        return ACTION_END_TURN
    if isinstance(action, (ConfirmSelection, SkipSelection)):
        if state.choice is None:
            return None
        return ACTION_END_TURN
    if isinstance(action, SelectCards):
        return _select_index(legal, state)
    if isinstance(action, PlayCard):
        return _play_index(legal, state)
    if isinstance(action, UsePotion):
        return _potion_index(legal, state)
    return None


def action_from_index(index: int, decision: CombatDecision) -> CombatAction | None:
    for row in decision.legal_actions:
        if index_for_legal(row, decision.state) == index:
            return row.action
    return None


def _select_index(legal: LegalAction, state: CombatView) -> int | None:
    action = legal.action
    if not isinstance(action, SelectCards) or state.choice is None or len(action.card_refs) != 1:
        return None
    zone = legal.zone_index
    if zone is None:
        zone = _zone_of(state.choice.cards, action.card_refs[0])
    if zone is None:
        return None
    gym_index = 1 + zone
    if gym_index >= ACTION_SPACE_SIZE:
        return None
    return gym_index


def _play_index(legal: LegalAction, state: CombatView) -> int | None:
    action = legal.action
    if not isinstance(action, PlayCard):
        return None
    zone = legal.zone_index if legal.zone_index is not None else _zone_of(state.hand, action.card_ref)
    if zone is None or zone >= MAX_HAND_SIZE:
        return None
    if action.target_ref is None:
        return 1 + zone
    target = _zone_of(state.enemies, action.target_ref)
    if target is None:
        target = _zone_of(state.allies, action.target_ref)
    if target is None or target >= MAX_ENEMIES:
        return None
    return 1 + MAX_HAND_SIZE + zone * MAX_ENEMIES + target


def _potion_index(legal: LegalAction, state: CombatView) -> int | None:
    action = legal.action
    if not isinstance(action, UsePotion):
        return None
    slot = legal.zone_index
    if slot is None:
        for potion in state.potions:
            if potion.ref == action.potion_ref:
                slot = potion.slot
                break
    if slot is None or slot < 0 or slot >= MAX_POTION_SLOTS:
        return None
    base = POTION_ACTION_START + slot * POTION_TARGET_OPTIONS
    if action.target_ref is None:
        return base
    target = _zone_of(state.enemies, action.target_ref)
    if target is None or target >= MAX_ENEMIES:
        return None
    return base + 1 + target


def _zone_of(creatures: tuple[CreatureView, ...] | tuple, ref: str) -> int | None:
    for creature in creatures:
        if creature.ref == ref:
            return creature.zone_index
    return None
