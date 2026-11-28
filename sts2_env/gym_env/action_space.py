"""Action space and masking logic."""

from __future__ import annotations

import numpy as np

from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.constants import (
    ACTION_END_TURN,
    ACTION_SPACE_SIZE,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    POTION_ACTION_SIZE,
    POTION_ACTION_START,
    POTION_TARGET_OPTIONS,
)


def is_potion_action(action: int) -> bool:
    return POTION_ACTION_START <= action < ACTION_SPACE_SIZE


def action_to_card_and_target(action: int) -> tuple[int | None, int | None]:
    """Convert action index to (hand_index, target_index).

    Returns (None, None) for end turn.
    Returns (hand_idx, None) for self/all-target cards.
    Returns (hand_idx, enemy_idx) for targeted cards.
    Returns (None, None) for potion actions.
    """
    if action == ACTION_END_TURN or is_potion_action(action):
        return None, None
    if action <= MAX_HAND_SIZE:
        return action - 1, None
    adjusted = action - 1 - MAX_HAND_SIZE
    hand_idx = adjusted // MAX_ENEMIES
    enemy_idx = adjusted % MAX_ENEMIES
    return hand_idx, enemy_idx


def action_to_potion_and_target(action: int) -> tuple[int | None, int | None]:
    """Convert action index to (slot_index, target_index) for potion actions."""
    if not is_potion_action(action):
        return None, None
    adjusted = action - POTION_ACTION_START
    if adjusted < 0 or adjusted >= POTION_ACTION_SIZE:
        return None, None
    slot_idx = adjusted // POTION_TARGET_OPTIONS
    if slot_idx >= MAX_POTION_SLOTS:
        return None, None
    target_offset = adjusted % POTION_TARGET_OPTIONS
    if target_offset == 0:
        return slot_idx, None
    return slot_idx, target_offset - 1


def get_action_mask(combat: CombatState, owner: Creature | None = None) -> np.ndarray:
    """Return the 115-wide mask for the simulator's legal rows.

    Bits are ``mask_from_legal``. A ``RANDOM_ENEMY`` card is the untargeted
    hand slot. A finished fight is an empty mask. A multi-select option that
    cannot be toggled has no bit. Hand slots past 9 and enemy slots past 4
    stay on the legal list and have no bit.
    """

    from sts2_env.agents.adapters.integer import mask_from_legal
    from sts2_env.agents.adapters.simulator import decision_from_combat

    player_id = None
    acting = owner if owner is not None else combat.primary_player
    if acting is not None:
        state = combat.combat_player_state_for(acting)
        if state is not None:
            player_id = state.player_state.player_id
    decision = decision_from_combat(combat, player_id=player_id)
    return mask_from_legal(decision.legal_actions, decision.state)
