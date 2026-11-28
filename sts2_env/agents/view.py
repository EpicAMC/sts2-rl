"""Frozen combat snapshot an agent is allowed to read.

``CombatView`` is not ``sts2_env.core.combat.CombatState``. The simulator
object stays mutable and keeps its name. This snapshot has no methods that
change a fight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EntityRef = str


@dataclass(frozen=True, slots=True)
class CardView:
    ref: EntityRef
    type_id: str
    zone: str | None = None
    zone_index: int | None = None
    cost: int | None = None
    star_cost: int | None = None
    card_type: str | None = None
    target: str | None = None
    upgraded: bool = False
    playable: bool | None = None
    base_damage: int | None = None
    base_block: int | None = None
    keywords: tuple[str, ...] = ()
    enchantments: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class IntentView:
    intent: str
    damage: int | None = None
    hits: int | None = None


@dataclass(frozen=True, slots=True)
class CreatureView:
    ref: EntityRef
    type_id: str
    hp: int
    max_hp: int
    block: int
    is_alive: bool
    zone_index: int | None = None
    powers: tuple[tuple[str, int], ...] = ()
    intents: tuple[IntentView, ...] = ()


@dataclass(frozen=True, slots=True)
class PotionView:
    ref: EntityRef
    slot: int
    potion_id: str
    target: str | None = None
    can_use: bool | None = None


@dataclass(frozen=True, slots=True)
class ChoiceView:
    """One in-combat card menu. ``kind`` stays ``card_select`` until a host emits another prompt."""

    kind: Literal["card_select"]
    prompt: str
    cards: tuple[CardView, ...]
    min_select: int
    max_select: int
    source_pile: str | None = None
    selected: tuple[EntityRef, ...] = ()
    can_confirm: bool = False
    can_skip: bool = False


@dataclass(frozen=True, slots=True)
class CombatView:
    source: Literal["simulator", "bridge"]
    player: CreatureView
    episode_id: str | None = None
    round_number: int | None = None
    energy: int | None = None
    max_energy: int | None = None
    stars: int | None = None
    hand: tuple[CardView, ...] = ()
    draw_count: int | None = None
    discard_count: int | None = None
    exhaust_count: int | None = None
    draw_ids: tuple[str, ...] | None = None
    discard_ids: tuple[str, ...] | None = None
    potions: tuple[PotionView, ...] = ()
    relics: tuple[str, ...] | None = None
    orbs: tuple[str, ...] = ()
    allies: tuple[CreatureView, ...] = ()
    enemies: tuple[CreatureView, ...] = ()
    choice: ChoiceView | None = None
