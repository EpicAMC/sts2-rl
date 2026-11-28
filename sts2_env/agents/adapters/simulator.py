"""Simulator host adapter. Builds a ``CombatView`` and applies a ``CombatAction``."""

from __future__ import annotations

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    UsePotion,
)
from sts2_env.agents.adapters._commands import simulator_command
from sts2_env.agents.decision import CombatDecision, LegalAction, dedupe_legal, normalize_action
from sts2_env.agents.view import (
    CardView,
    ChoiceView,
    CombatView,
    CreatureView,
    IntentView,
    PotionView,
)
from sts2_env.core.combat import CombatState
from sts2_env.core.combat_player import CombatPlayerState
from sts2_env.core.creature import Creature
from sts2_env.core.enums import PotionTargetType, TargetType


def decision_from_combat(
    combat: CombatState,
    *,
    episode_id: str | None = None,
    player_id: int | None = None,
) -> CombatDecision:
    """Project one simulator fight into a decision.

    This is the legality walk ``RunManager._actions_combat`` and
    ``get_action_mask`` both read. ``select_player`` stays on the run manager.
    A multi-select option ``can_toggle`` rejects is not a row. ``RANDOM_ENEMY``
    is one untargeted play, because the fight picks the enemy itself. A
    finished fight has no rows. ``player_id`` selects the acting player. Outside
    a card menu, a missing or dead id becomes the first living player.
    """

    selected = _resolved_actor(combat, player_id)
    state = _view_from_combat(combat, selected, episode_id)
    legal = dedupe_legal(_legal_from_combat(combat, selected))
    return CombatDecision(state=state, legal_actions=legal)


def apply(combat: CombatState, action: CombatAction, *, player_id: int | None = None) -> bool:
    """Resolve ``action`` against the current piles and call the host.

    ``player_id`` is the acting player. The default is the first living
    player, matching ``decision_from_combat``.
    """

    decision = decision_from_combat(combat, player_id=player_id)
    action = normalize_action(action, decision.state)
    if not any(action == item.action for item in decision.legal_actions):
        return False
    command = simulator_command(combat, action)
    if command is None:
        return False
    return _execute(combat, command, action)


def _execute(combat: CombatState, command, action: CombatAction) -> bool:
    if command.op == "end_turn":
        combat.end_player_turn()
        return True
    if command.op == "play_card":
        if not isinstance(action, PlayCard) or command.hand_index is None:
            return False
        owner = _owner_of_card(combat, action.card_ref)
        if owner is None:
            return False
        return bool(combat.play_card_from_creature(owner, command.hand_index, command.target_index))
    if command.op == "use_potion":
        if not isinstance(action, UsePotion) or command.slot is None:
            return False
        owner = _owner_of_potion(combat, action.potion_ref)
        if owner is None:
            return False
        return bool(combat.use_potion(command.slot, target_index=command.target_index, owner=owner))
    if command.op in ("confirm", "skip"):
        return bool(combat.resolve_pending_choice(None))
    if command.op == "select_cards":
        choice = combat.pending_choice
        if choice is None:
            return False
        if not choice.is_multi:
            if len(command.choice_indexes) != 1:
                return False
            return bool(combat.resolve_pending_choice(command.choice_indexes[0]))
        for index in command.choice_indexes:
            if not combat.resolve_pending_choice(index):
                return False
        if len(command.choice_indexes) != 1 and combat.pending_choice is not None:
            return bool(combat.resolve_pending_choice(None))
        return True
    return False


def _controllable_states(combat: CombatState) -> list[CombatPlayerState]:
    return [
        state
        for state in combat.combat_player_states
        if state.creature.is_alive and state.creature.is_player
    ]


def _state_by_id(combat: CombatState, player_id: int | None) -> CombatPlayerState | None:
    if player_id is None:
        return None
    for state in combat.combat_player_states:
        if state.player_state.player_id == player_id:
            return state
    return None


def _resolved_actor(combat: CombatState, player_id: int | None) -> CombatPlayerState:
    """Match the player ``_actions_combat`` used to select before it listed plays.

    A card menu and a finished fight keep the requested id, including a dead
    one. A normal turn substitutes the first living player.
    """

    exact = _state_by_id(combat, player_id)
    if combat.is_over or combat.pending_choice is not None:
        if exact is not None:
            return exact
    else:
        living = _controllable_states(combat)
        if player_id is not None:
            for state in living:
                if state.player_state.player_id == player_id:
                    return state
        if living:
            return living[0]
        if exact is not None:
            return exact
    living = _controllable_states(combat)
    return living[0] if living else combat.current_player_state


def _view_from_combat(
    combat: CombatState,
    selected: CombatPlayerState,
    episode_id: str | None,
) -> CombatView:
    owner = selected.creature
    allies = combat.get_player_allies_of(owner)
    choice = _choice_view(combat)
    return CombatView(
        source="simulator",
        episode_id=episode_id,
        round_number=combat.round_number,
        player=_creature_view(owner, _player_ref(selected), "player", None),
        energy=selected.energy,
        max_energy=combat.max_energy,
        stars=selected.stars,
        hand=tuple(
            _card_view(
                card,
                "hand",
                index,
                owner,
                playable=combat.can_play_card(card),
            )
            for index, card in enumerate(selected.hand)
        ),
        draw_count=len(selected.draw),
        discard_count=len(selected.discard),
        exhaust_count=len(selected.exhaust),
        draw_ids=tuple(card.card_id.name for card in selected.draw),
        discard_ids=tuple(card.card_id.name for card in selected.discard),
        potions=tuple(_potion_views(combat, selected)),
        relics=tuple(_relic_name(relic) for relic in selected.relics),
        orbs=_orb_names(selected.orb_queue),
        allies=tuple(
            _creature_view(
                ally,
                _player_ref(combat.combat_player_state_for(ally)),
                "player",
                index,
            )
            for index, ally in enumerate(allies)
            if combat.combat_player_state_for(ally) is not None
        ),
        enemies=tuple(
            _creature_view(
                enemy,
                f"sim:enemy:{enemy.combat_id}",
                enemy.monster_id or "UNKNOWN",
                index,
                intents=_enemy_intents(combat, enemy),
            )
            for index, enemy in enumerate(combat.enemies)
        ),
        choice=choice,
    )


def _legal_from_combat(combat: CombatState, selected: CombatPlayerState) -> list[LegalAction]:
    if combat.is_over:
        return []
    if combat.pending_choice is not None:
        return _choice_rows(combat)
    rows = [LegalAction(action=EndTurn(), summary="End turn")]
    if not (selected.creature.is_alive and selected.creature.is_player):
        return rows
    rows.extend(_potion_rows(combat, selected))
    rows.extend(_play_rows(combat, selected))
    return rows


def _play_rows(combat: CombatState, selected: CombatPlayerState) -> list[LegalAction]:
    owner = selected.creature
    rows: list[LegalAction] = []
    for hand_index, card in enumerate(selected.hand):
        if not combat.can_play_card(card):
            continue
        target_type = card.target_type_for(owner)
        if target_type in {TargetType.ANY_ENEMY, TargetType.ANY_ALLY}:
            targets = (
                combat.enemies
                if target_type == TargetType.ANY_ENEMY
                else combat.get_player_allies_of(owner)
            )
            for target_index, creature in enumerate(targets):
                if not creature.is_alive:
                    continue
                target_ref, target_name = _play_target(combat, target_type, creature, target_index)
                if target_ref is None:
                    continue
                rows.append(_play_legal(combat, owner, card, hand_index, target_ref, target_name))
            continue
        rows.append(_play_legal(combat, owner, card, hand_index, None, None))
    return rows


def _play_target(
    combat: CombatState,
    target_type: TargetType,
    creature: Creature,
    target_index: int,
) -> tuple[str | None, str | None]:
    if target_type == TargetType.ANY_ALLY:
        ally_state = combat.combat_player_state_for(creature)
        if ally_state is None:
            return None, None
        return _player_ref(ally_state), ally_state.player_state.character_id
    return f"sim:enemy:{creature.combat_id}", creature.monster_id or f"Target_{target_index}"


def _play_legal(
    combat: CombatState,
    owner: Creature,
    card,
    hand_index: int,
    target_ref: str | None,
    target_name: str | None,
) -> LegalAction:
    summary = f"Play {card.card_id.name} from hand[{hand_index}]"
    if target_name is not None:
        summary += f" -> {target_name}"
    return LegalAction(
        action=PlayCard(card_ref=f"sim:card:{card.instance_id}", target_ref=target_ref),
        summary=summary,
        energy_cost=combat.modified_card_cost(owner, card),
        star_cost=combat.modified_star_cost(owner, card),
        zone_index=hand_index,
    )


def _potion_rows(combat: CombatState, selected: CombatPlayerState) -> list[LegalAction]:
    owner = selected.creature
    rows: list[LegalAction] = []
    for slot, potion in enumerate(selected.potions):
        if potion is None:
            continue
        if potion.target_type == PotionTargetType.ANY_ENEMY:
            for target_index, creature in enumerate(combat.enemies):
                if not creature.is_alive or not combat.can_use_potion(slot, target_index=target_index, owner=owner):
                    continue
                target_name = creature.monster_id or None
                rows.append(
                    _potion_legal(
                        slot,
                        potion.potion_id,
                        f"sim:enemy:{creature.combat_id}",
                        target_name,
                    )
                )
            continue
        if combat.can_use_potion(slot, owner=owner):
            rows.append(_potion_legal(slot, potion.potion_id, None, None))
    return rows


def _potion_legal(
    slot: int,
    potion_id: str,
    target_ref: str | None,
    target_name: str | None,
) -> LegalAction:
    summary = f"Use {potion_id} from slot {slot}"
    if target_name is not None:
        summary += f" -> {target_name}"
    return LegalAction(
        action=UsePotion(potion_ref=f"sim:potion:{slot}:{potion_id}", target_ref=target_ref),
        summary=summary,
        zone_index=slot,
    )


def _choice_rows(combat: CombatState) -> list[LegalAction]:
    choice = combat.pending_choice
    if choice is None:
        return []
    rows: list[LegalAction] = []
    if choice.can_confirm():
        rows.append(
            LegalAction(
                action=ConfirmSelection(),
                summary="Confirm / skip",
                prompt=choice.prompt,
            )
        )
    for index, option in enumerate(choice.options):
        if choice.is_multi and not choice.can_toggle(index):
            continue
        selected = " [selected]" if index in choice.selected_indices else ""
        pile = option.source_pile
        summary = f"Choose {option.card.card_id.name}"
        if pile:
            summary += f" from {pile}"
        summary += selected
        rows.append(
            LegalAction(
                action=SelectCards(card_refs=(f"sim:card:{option.card.instance_id}",)),
                summary=summary,
                source_pile=pile,
                prompt=choice.prompt,
                zone_index=index,
            )
        )
    return rows


def _choice_view(combat: CombatState) -> ChoiceView | None:
    choice = combat.pending_choice
    if choice is None:
        return None
    cards = tuple(
        _card_view(option.card, "choice", index, getattr(option.card, "owner", None), playable=None)
        for index, option in enumerate(choice.options)
    )
    selected = tuple(cards[index].ref for index in sorted(choice.selected_indices) if index < len(cards))
    source_pile = choice.options[0].source_pile if choice.options else None
    return ChoiceView(
        kind="card_select",
        prompt=choice.prompt,
        source_pile=source_pile,
        cards=cards,
        min_select=choice.min_choices,
        max_select=choice.max_choices,
        selected=selected,
        can_confirm=choice.can_confirm(),
        can_skip=choice.allow_skip,
    )


def _potion_views(combat: CombatState, selected: CombatPlayerState) -> list[PotionView]:
    views: list[PotionView] = []
    for index, potion in enumerate(selected.potions):
        if potion is None:
            continue
        if potion.target_type == PotionTargetType.ANY_ENEMY:
            can_use = any(
                combat.can_use_potion(index, target_index=enemy_index, owner=selected.creature)
                for enemy_index, enemy in enumerate(combat.enemies)
                if enemy.is_alive
            )
        else:
            can_use = combat.can_use_potion(index, owner=selected.creature)
        views.append(
            PotionView(
                ref=f"sim:potion:{index}:{potion.potion_id}",
                slot=index,
                potion_id=potion.potion_id,
                target=potion.target_type.name,
                can_use=can_use,
            )
        )
    return views


def _card_view(card, zone: str, index: int, owner, *, playable: bool | None) -> CardView:
    target = card.target_type_for(owner).name if owner is not None else card.target_type.name
    return CardView(
        ref=f"sim:card:{card.instance_id}",
        type_id=card.card_id.name,
        zone=zone,
        zone_index=index,
        cost=card.cost,
        star_cost=card.star_cost,
        card_type=card.card_type.name,
        target=target,
        upgraded=bool(card.upgraded),
        playable=playable,
        base_damage=card.base_damage,
        base_block=card.base_block,
        keywords=tuple(sorted(str(keyword) for keyword in card.keywords)),
        enchantments=tuple(sorted((str(name), int(amount)) for name, amount in card.enchantments.items())),
    )


def _creature_view(
    creature: Creature,
    ref: str,
    type_id: str,
    zone_index: int | None,
    intents: tuple[IntentView, ...] = (),
) -> CreatureView:
    return CreatureView(
        ref=ref,
        type_id=type_id,
        zone_index=zone_index,
        hp=creature.current_hp,
        max_hp=creature.max_hp,
        block=creature.block,
        is_alive=creature.is_alive,
        powers=tuple(
            (getattr(power.power_id, "name", str(power.power_id)), int(power.amount))
            for power in creature.powers.values()
        ),
        intents=intents,
    )


def _enemy_intents(combat: CombatState, enemy: Creature) -> tuple[IntentView, ...]:
    ai = combat.enemy_ais.get(enemy.combat_id)
    move = getattr(ai, "current_move", None)
    if move is None:
        return ()
    return tuple(
        IntentView(intent=intent.intent_type.name, damage=intent.damage, hits=intent.hits)
        for intent in move.intents
    )


def _owner_of_card(combat: CombatState, ref: str) -> Creature | None:
    prefix = "sim:card:"
    if not ref.startswith(prefix):
        return None
    try:
        instance_id = int(ref[len(prefix):])
    except ValueError:
        return None
    for state in combat.combat_player_states:
        for card in state.hand:
            if card.instance_id == instance_id:
                return state.creature
    return None


def _owner_of_potion(combat: CombatState, ref: str) -> Creature | None:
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
            return state.creature
    return None


def _player_ref(state: CombatPlayerState | None) -> str:
    if state is None:
        return "sim:player:0"
    return f"sim:player:{state.player_state.player_id}"


def _relic_name(relic) -> str:
    relic_id = getattr(relic, "relic_id", relic)
    return getattr(relic_id, "name", str(relic_id))


def _orb_names(queue) -> tuple[str, ...]:
    if queue is None:
        return ()
    return tuple(orb.orb_type.name for orb in getattr(queue, "orbs", ()))
