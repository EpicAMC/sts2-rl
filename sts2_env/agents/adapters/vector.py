"""Derived float layouts. ``CombatView`` does not store either vector.

``encode_view_legacy_bridge`` reproduces ``StateAdapter.encode_observation``,
including the missing star channel, so current checkpoints see the bytes they
were trained on. ``encode_view`` is encoder id ``combat_view_v1``. It writes
``MISSING_VALUE`` where the host left a fact unreported.
"""

from __future__ import annotations

import numpy as np

from sts2_env.agents.view import CardView, CombatView, CreatureView
from sts2_env.core.constants import MAX_ENEMIES, MAX_HAND_SIZE
from sts2_env.core.enums import CardId
from sts2_env.gym_env.observation import (
    CARD_FEATURES,
    ENEMY_FEATURES,
    INTENT_TYPES,
    NUM_CARD_IDS,
    NUM_INTENT_TYPES,
    OBS_SIZE,
    _CARD_ID_TO_IDX,
    _ENEMY_INTENT_SLOT_OFFSETS,
    _ENEMY_POWERS_OFFSET,
)

MISSING_VALUE = -1.0
ENCODER_LEGACY_BRIDGE = "legacy_bridge"
ENCODER_COMBAT_VIEW_V1 = "combat_view_v1"

_PLAYER_POWERS = ("STRENGTH", "DEXTERITY", "VULNERABLE", "WEAK", "FRAIL", "ARTIFACT")
_ENEMY_POWER_NAMES = ("VULNERABLE", "WEAK", "STRENGTH")
# StateAdapter maps five names and leaves Heal as an empty one-hot, even though
# the allocated one-hot is six wide.
_LEGACY_INTENTS = {
    "ATTACK": 0,
    "MULTI_ATTACK": 1,
    "DEFEND": 2,
    "BUFF": 3,
    "DEBUFF": 4,
}


def encode_view(state: CombatView) -> np.ndarray:
    """Gym-sized vector with the star channel present. Unreported numbers are -1."""

    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    player = state.player
    obs[0] = 0.0 if player.max_hp <= 0 else player.hp / player.max_hp
    obs[1] = player.block / 50.0
    obs[2] = _scaled(state.energy, 10.0)
    obs[3] = _scaled(state.max_energy, 10.0)
    obs[4] = _scaled(state.stars, 5.0)
    _write_powers(obs, 5, player, _PLAYER_POWERS, 20.0)
    index = 5 + len(_PLAYER_POWERS)
    index = _write_hand(obs, index, state.hand, missing=True)
    obs[index] = _scaled(state.draw_count, 20.0)
    obs[index + 1] = _scaled(state.discard_count, 20.0)
    obs[index + 2] = _scaled(state.exhaust_count, 20.0)
    index += 6
    _write_enemies_gym(obs, index, state.enemies)
    return obs


def encode_view_legacy_bridge(state: CombatView) -> np.ndarray:
    """Byte-compatible with ``StateAdapter.encode_observation`` on bridge JSON."""

    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    player = state.player
    max_hp = 1 if player.max_hp is None else player.max_hp
    obs[0] = (0 if player.hp is None else player.hp) / max(max_hp, 1)
    obs[1] = (0 if player.block is None else player.block) / 50.0
    obs[2] = (0 if state.energy is None else state.energy) / 10.0
    obs[3] = (3 if state.max_energy is None else state.max_energy) / 10.0
    _write_powers(obs, 4, player, _PLAYER_POWERS, 20.0)
    index = 4 + len(_PLAYER_POWERS)
    index = _write_hand(obs, index, state.hand, missing=False)
    obs[index] = (0 if state.draw_count is None else state.draw_count) / 20.0
    obs[index + 1] = (0 if state.discard_count is None else state.discard_count) / 20.0
    obs[index + 2] = (0 if state.exhaust_count is None else state.exhaust_count) / 20.0
    index += 6
    _write_enemies_legacy(obs, index, state.enemies)
    return obs


def _scaled(value: int | None, divisor: float) -> float:
    if value is None:
        return MISSING_VALUE
    return value / divisor


def _write_powers(
    obs: np.ndarray,
    index: int,
    creature: CreatureView,
    names: tuple[str, ...],
    divisor: float,
) -> None:
    amounts = {name.upper(): amount for name, amount in creature.powers}
    for offset, name in enumerate(names):
        obs[index + offset] = amounts.get(name, 0) / divisor


def _write_hand(obs: np.ndarray, index: int, hand: tuple[CardView, ...], *, missing: bool) -> int:
    for slot in range(MAX_HAND_SIZE):
        if slot < len(hand):
            card = hand[slot]
            card_enum = _card_enum(card.type_id)
            if card_enum is not None and card_enum in _CARD_ID_TO_IDX:
                obs[index] = (_CARD_ID_TO_IDX[card_enum] + 1) / (NUM_CARD_IDS + 1)
            cost = 0 if card.cost is None else card.cost
            damage = 0 if card.base_damage is None else card.base_damage
            block = 0 if card.base_block is None else card.base_block
            if missing and card.cost is None:
                obs[index + 1] = MISSING_VALUE
            else:
                obs[index + 1] = max(0, cost) / 5.0
            if missing and card.base_damage is None:
                obs[index + 2] = MISSING_VALUE
            else:
                obs[index + 2] = damage / 50.0
            if missing and card.base_block is None:
                obs[index + 3] = MISSING_VALUE
            else:
                obs[index + 3] = block / 50.0
            obs[index + 4] = 1.0 if (card.card_type or "").upper() == "ATTACK" else 0.0
        index += CARD_FEATURES
    return index


def _write_enemies_gym(obs: np.ndarray, index: int, enemies: tuple[CreatureView, ...]) -> None:
    for slot in range(MAX_ENEMIES):
        if slot < len(enemies):
            enemy = enemies[slot]
            obs[index] = 1.0 if enemy.is_alive else 0.0
            obs[index + 1] = 0.0 if enemy.max_hp <= 0 else enemy.hp / enemy.max_hp
            obs[index + 2] = enemy.block / 50.0
            if enemy.is_alive:
                for intent_slot, intent in enumerate(enemy.intents[: len(_ENEMY_INTENT_SLOT_OFFSETS)]):
                    base = index + _ENEMY_INTENT_SLOT_OFFSETS[intent_slot]
                    intent_index = _gym_intent_index(intent.intent)
                    if intent_index >= 0:
                        obs[base + intent_index] = 1.0
                    if intent.damage is None:
                        obs[base + NUM_INTENT_TYPES] = MISSING_VALUE
                    else:
                        obs[base + NUM_INTENT_TYPES] = intent.damage / 30.0
                    if intent.hits is None:
                        obs[base + NUM_INTENT_TYPES + 1] = MISSING_VALUE
                    else:
                        obs[base + NUM_INTENT_TYPES + 1] = intent.hits / 5.0
            amounts = {name.upper(): amount for name, amount in enemy.powers}
            for offset, name in enumerate(_ENEMY_POWER_NAMES):
                obs[index + _ENEMY_POWERS_OFFSET + offset] = amounts.get(name, 0) / 10.0
        index += ENEMY_FEATURES


def _write_enemies_legacy(obs: np.ndarray, index: int, enemies: tuple[CreatureView, ...]) -> None:
    for slot in range(MAX_ENEMIES):
        if slot < len(enemies):
            enemy = enemies[slot]
            max_hp = max(enemy.max_hp or 1, 1)
            obs[index] = 1.0 if enemy.is_alive else 0.0
            obs[index + 1] = enemy.hp / max_hp
            obs[index + 2] = enemy.block / 50.0
            if enemy.is_alive:
                if enemy.intents:
                    intent = enemy.intents[0]
                    intent_index = _LEGACY_INTENTS.get(intent.intent, -1)
                    damage = 0 if intent.damage is None else intent.damage
                    hits = 1 if intent.hits is None else intent.hits
                else:
                    intent_index = -1
                    damage = 0
                    hits = 1
                if 0 <= intent_index < NUM_INTENT_TYPES:
                    obs[index + 3 + intent_index] = 1.0
                obs[index + 3 + NUM_INTENT_TYPES] = damage / 30.0
                obs[index + 3 + NUM_INTENT_TYPES + 1] = hits / 5.0
            amounts = {name.upper(): amount for name, amount in enemy.powers}
            obs[index + 3 + NUM_INTENT_TYPES + 2] = amounts.get("VULNERABLE", 0) / 10.0
            obs[index + 3 + NUM_INTENT_TYPES + 3] = amounts.get("WEAK", 0) / 10.0
            obs[index + 3 + NUM_INTENT_TYPES + 4] = amounts.get("STRENGTH", 0) / 10.0
        index += ENEMY_FEATURES


def _card_enum(type_id: str) -> CardId | None:
    try:
        return CardId[type_id]
    except KeyError:
        return None


def _gym_intent_index(name: str) -> int:
    for index, intent in enumerate(INTENT_TYPES):
        if intent.name == name:
            return index
    return -1
