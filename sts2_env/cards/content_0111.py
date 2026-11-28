"""Cards added in the 0.111.1 client.

Multiplayer-only cards stay in their character pools. Single-player rewards
skip them through CardMultiplayerConstraint on the decompiled card model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sts2_env.cards.base import CardInstance, _get_next_id
from sts2_env.cards.registry import (
    register_after_card_entered_combat_hook,
    register_after_card_exhausted_hook,
    register_effect,
)
from sts2_env.core.creature import Creature
from sts2_env.core.damage import apply_damage, calculate_block, calculate_damage
from sts2_env.core.enums import (
    CardId,
    CardRarity,
    CardType,
    MapPointType,
    OrbType,
    PowerId,
    TargetType,
    ValueProp,
)

if TYPE_CHECKING:
    from sts2_env.core.combat import CombatState

def _owner(card: CardInstance, combat: CombatState) -> Creature:
    return getattr(card, "owner", None) or combat.player


def living_player_teammates(combat: CombatState, owner: Creature) -> list[Creature]:
    """Living players on the owner's side, including the owner.

    C# GetTeammatesOf includes the card owner. CombatState.get_teammates_of
    returns allies only.
    """
    teammates: list[Creature] = []
    for state in getattr(combat, "combat_player_states", ()):
        creature = state.creature
        if creature.is_alive and creature.is_player and creature.side == owner.side:
            teammates.append(creature)
    if not teammates and owner.is_alive:
        teammates.append(owner)
    return teammates


def tick_dowsing_on_map_move(run_state: object, point: object) -> None:
    """Count an unknown map room on each Dowsing in a deck.

    At 5, the deck card becomes Abundance. The simulator enters one room at
    a time, so the decompiled CurrentRoomCount <= 1 check is already true.
    """
    if point is None or getattr(point, "point_type", None) != MapPointType.UNKNOWN:
        return
    players = getattr(run_state, "players", None)
    if not players:
        player = getattr(run_state, "player", None)
        players = (player,) if player is not None else ()
    for player in players:
        deck = getattr(player, "deck", None)
        if not isinstance(deck, list):
            continue
        for index, card in enumerate(list(deck)):
            if getattr(card, "card_id", None) != CardId.DOWSING:
                continue
            entered = int(card.effect_vars.get("rooms_entered", 0)) + 1
            card.effect_vars["rooms_entered"] = entered
            if entered < int(card.effect_vars.get("rooms", 5)):
                continue
            from sts2_env.cards.factory import create_card

            deck[index] = create_card(CardId.ABUNDANCE)


@register_effect(CardId.SIDESTEP)
def sidestep(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    combat.apply_power_to(
        owner,
        PowerId.ENERGY_NEXT_TURN,
        card.effect_vars.get("energy", 1),
        applier=owner,
    )


def make_sidestep(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.SIDESTEP,
        cost=0,
        card_type=CardType.SKILL,
        target_type=TargetType.SELF,
        rarity=CardRarity.UNCOMMON,
        effect_vars={"energy": 2 if upgraded else 1},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.BLADE_SYMPHONY)
def blade_symphony(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    from sts2_env.cards.silent import _make_shiv

    owner = _owner(card, combat)
    count = card.effect_vars.get("cards", 2)
    for ally in living_player_teammates(combat, owner):
        for _ in range(count):
            combat.add_generated_card_to_creature_hand(ally, _make_shiv())


def make_blade_symphony(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.BLADE_SYMPHONY,
        cost=1 if upgraded else 2,
        card_type=CardType.SKILL,
        target_type=TargetType.ALL_ALLIES,
        rarity=CardRarity.UNCOMMON,
        effect_vars={"cards": 2},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.CONCOCT)
def concoct(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    ally = target or _owner(card, combat)
    combat.apply_power_to(
        ally,
        PowerId.CONCOCT,
        card.effect_vars.get("concoct_power", 3),
        applier=_owner(card, combat),
    )


def make_concoct(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.CONCOCT,
        cost=0,
        card_type=CardType.SKILL,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.UNCOMMON,
        effect_vars={"concoct_power": 4 if upgraded else 3},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.FADE)
def fade(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    ally = target or _owner(card, combat)
    combat.apply_power_to(
        ally,
        PowerId.FADE,
        card.effect_vars.get("dexterity", 6),
        applier=_owner(card, combat),
    )


def make_fade(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.FADE,
        cost=0,
        card_type=CardType.SKILL,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.UNCOMMON,
        keywords=frozenset({"retain"}),
        effect_vars={"dexterity": 9 if upgraded else 6},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.BLAZE)
def blaze(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    ally = target or _owner(card, combat)
    combat.apply_power_to(
        ally,
        PowerId.STRENGTH,
        card.effect_vars.get("strength", 5),
        applier=_owner(card, combat),
    )


def make_blaze(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.BLAZE,
        cost=2,
        card_type=CardType.SKILL,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.UNCOMMON,
        effect_vars={"strength": 7 if upgraded else 5},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


def _reduce_midnight_cost(card: CardInstance, amount: int) -> None:
    if amount <= 0:
        return
    current = card.cost if card.cost is not None and card.cost > 0 else 0
    card.set_combat_cost(max(0, current - amount))


@register_effect(CardId.MIDNIGHT)
def midnight(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    assert target is not None
    owner = _owner(card, combat)
    damage = calculate_damage(card.base_damage, owner, target, ValueProp.MOVE, combat)
    apply_damage(target, damage, ValueProp.MOVE, combat, owner)


@register_after_card_entered_combat_hook(CardId.MIDNIGHT)
def midnight_after_card_entered_combat(
    listener: CardInstance,
    entered: CardInstance,
    owner: Creature,
    combat: CombatState,
) -> None:
    if listener is not entered or listener.combat_vars.get("_is_clone"):
        return
    _reduce_midnight_cost(listener, int(getattr(combat, "exhaust_count_this_combat", 0) or 0))


@register_after_card_exhausted_hook(CardId.MIDNIGHT)
def midnight_after_card_exhausted(
    listener: CardInstance,
    exhausted: CardInstance,
    combat: CombatState,
) -> None:
    if listener.combat_vars.get("_is_clone"):
        return
    _reduce_midnight_cost(listener, 1)


def make_midnight(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.MIDNIGHT,
        cost=12,
        card_type=CardType.ATTACK,
        target_type=TargetType.ANY_ENEMY,
        rarity=CardRarity.RARE,
        base_damage=72 if upgraded else 60,
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.OUTRAGE)
def outrage(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    assert target is not None
    owner = _owner(card, combat)
    damage = calculate_damage(card.base_damage, owner, target, ValueProp.MOVE, combat)
    apply_damage(target, damage, ValueProp.MOVE, combat, owner)
    from sts2_env.cards.base import new_card_instance_id

    for ally in living_player_teammates(combat, owner):
        clone = card.clone(new_card_instance_id())
        clone.owner = ally
        combat.add_generated_card_to_creature_discard(ally, clone)


def make_outrage(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.OUTRAGE,
        cost=0,
        card_type=CardType.ATTACK,
        target_type=TargetType.ANY_ENEMY,
        rarity=CardRarity.UNCOMMON,
        base_damage=13 if upgraded else 9,
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.HIBERNATE)
def hibernate(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    combat.apply_power_to(owner, PowerId.HIBERNATE, 1, applier=owner)
    for _ in range(card.effect_vars.get("repeat", 2)):
        combat.channel_orb(owner, OrbType.FROST)


def make_hibernate(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.HIBERNATE,
        cost=2,
        card_type=CardType.SKILL,
        target_type=TargetType.SELF,
        rarity=CardRarity.UNCOMMON,
        effect_vars={"repeat": 3 if upgraded else 2},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.IMITATION_LEARNING)
def imitation_learning(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    ally = target or owner
    existing = owner.powers.get(PowerId.IMITATION_LEARNING)
    amount = card.effect_vars.get("imitation_learning_power", 2)
    if existing is not None and getattr(existing, "target_player", None) is ally:
        existing.amount += amount
        return
    combat.apply_power_to(owner, PowerId.IMITATION_LEARNING, amount, applier=owner)
    applied = owner.powers.get(PowerId.IMITATION_LEARNING)
    if applied is not None:
        applied.target_player = ally


def make_imitation_learning(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.IMITATION_LEARNING,
        cost=1,
        card_type=CardType.SKILL,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.RARE,
        keywords=frozenset({"exhaust"}),
        effect_vars={"imitation_learning_power": 3 if upgraded else 2},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.ONE_FOR_ALL)
def one_for_all(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    amount = card.effect_vars.get("one_for_all_power", 3)
    for state in getattr(combat, "combat_player_states", ()):
        creature = state.creature
        if creature.is_alive and creature.is_player:
            combat.apply_power_to(creature, PowerId.ONE_FOR_ALL, amount, applier=owner)
    if not getattr(combat, "combat_player_states", ()):
        combat.apply_power_to(owner, PowerId.ONE_FOR_ALL, amount, applier=owner)


def make_one_for_all(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.ONE_FOR_ALL,
        cost=1,
        card_type=CardType.POWER,
        target_type=TargetType.ALL_ALLIES,
        rarity=CardRarity.RARE,
        effect_vars={"one_for_all_power": 4 if upgraded else 3},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.CACOPHONY)
def cacophony(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    combat.apply_power_to(
        owner,
        PowerId.CACOPHONY,
        card.effect_vars.get("damage", 66),
        applier=owner,
    )


def make_cacophony(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.CACOPHONY,
        cost=2,
        card_type=CardType.POWER,
        target_type=TargetType.SELF,
        rarity=CardRarity.RARE,
        effect_vars={"cards": 33, "damage": 99 if upgraded else 66},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.SOULBOUND)
def soulbound(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    ally = target or _owner(card, combat)
    combat.apply_power_to(ally, PowerId.SOULBOUND, 1, applier=_owner(card, combat))


def make_soulbound(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.SOULBOUND,
        cost=1,
        card_type=CardType.POWER,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.UNCOMMON,
        keywords=frozenset({"innate"}) if upgraded else frozenset(),
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.UNDERWORLD)
def underworld(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    combat.apply_power_to(owner, PowerId.UNDERWORLD, 1, applier=owner)


def make_underworld(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.UNDERWORLD,
        cost=2,
        card_type=CardType.SKILL,
        target_type=TargetType.SELF,
        rarity=CardRarity.UNCOMMON,
        keywords=frozenset() if upgraded else frozenset({"exhaust"}),
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.CONSTELLATION)
def constellation(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    ally = target or _owner(card, combat)
    combat.draw_cards(ally, card.effect_vars.get("cards", 1))
    combat.gain_energy(ally, card.effect_vars.get("energy", 1))
    block = calculate_block(card.base_block, ally, ValueProp.MOVE, combat, card_source=card)
    if block > 0:
        ally.gain_block(block)


def make_constellation(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.CONSTELLATION,
        cost=0,
        card_type=CardType.SKILL,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.UNCOMMON,
        star_cost=2,
        base_block=12 if upgraded else 9,
        effect_vars={"cards": 1, "energy": 1},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.PLOT)
def plot(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    amount = card.effect_vars.get("cards", 2)
    for ally in living_player_teammates(combat, owner):
        combat.apply_power_to(ally, PowerId.DRAW_CARDS_NEXT_TURN, amount, applier=owner)


def make_plot(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.PLOT,
        cost=1,
        card_type=CardType.SKILL,
        target_type=TargetType.ALL_ALLIES,
        rarity=CardRarity.UNCOMMON,
        effect_vars={"cards": 3 if upgraded else 2},
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.TUTOR)
def tutor(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    ally = target or _owner(card, combat)
    state = combat.combat_player_state_for(ally)
    if state is None or not state.draw:
        return
    candidates = list(state.draw)

    def _move(selected: CardInstance | None) -> None:
        if selected is None:
            return
        combat.move_card_to_creature_hand(ally, selected)

    combat.request_card_choice(
        prompt="Tutor",
        cards=candidates,
        source_pile="draw",
        resolver=_move,
        owner=ally,
    )


def make_tutor(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.TUTOR,
        cost=0 if upgraded else 1,
        card_type=CardType.SKILL,
        target_type=TargetType.ANY_ALLY,
        rarity=CardRarity.RARE,
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


@register_effect(CardId.ABUNDANCE)
def abundance(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    from sts2_env.cards.factory import create_card, eligible_character_cards

    owner = _owner(card, combat)
    character_id = getattr(owner, "character_id", None)
    if not character_id:
        return
    candidates = eligible_character_cards(
        character_id,
        card_type=CardType.POWER,
        generation_context="combat",
        is_multiplayer=len(getattr(combat, "combat_player_states", ())) > 1,
    )
    if not candidates:
        return
    rng = combat.combat_card_generation_rng
    pick_count = min(3, len(candidates))
    chosen_ids = rng.sample(candidates, pick_count) if hasattr(rng, "sample") else [
        rng.choice(candidates) for _ in range(pick_count)
    ]
    offers = [create_card(card_id, upgraded=True) for card_id in chosen_ids]

    def _take(selected: CardInstance | None) -> None:
        if selected is None:
            return
        selected.set_temporary_free_this_turn()
        combat.add_generated_card_to_creature_hand(owner, selected)

    combat.request_card_choice(
        prompt="Abundance",
        cards=offers,
        source_pile="none",
        resolver=_take,
        owner=owner,
    )


def make_abundance(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.ABUNDANCE,
        cost=0 if upgraded else 1,
        card_type=CardType.SKILL,
        target_type=TargetType.SELF,
        rarity=CardRarity.ANCIENT,
        keywords=frozenset({"exhaust"}),
        can_be_generated_in_combat=False,
        upgraded=upgraded,
        instance_id=_get_next_id(),
    )


def make_dowsing(upgraded: bool = False) -> CardInstance:
    return CardInstance(
        card_id=CardId.DOWSING,
        cost=-1,
        card_type=CardType.QUEST,
        target_type=TargetType.NONE,
        rarity=CardRarity.QUEST,
        keywords=frozenset({"unplayable"}),
        effect_vars={"rooms_entered": 0, "rooms": 5},
        can_be_generated_in_combat=False,
        upgraded=False,
        instance_id=_get_next_id(),
    )
