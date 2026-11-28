"""Bridge JSON adapter.

A message ``ref`` is the copy id. Version 1 messages omit it, and this module
mints ``bridge:card:{zone}:{index}:{type_id}`` for that decision only.
Snapshot fields stay ``None`` or empty when the key is missing.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

from sts2_env.agents.actions import EndTurn, PlayCard, SelectCards, SkipSelection, UsePotion
from sts2_env.agents.adapters._commands import bridge_wire
from sts2_env.agents.decision import CombatDecision, LegalAction, dedupe_legal, normalize_action
from sts2_env.agents.view import (
    CardView,
    ChoiceView,
    CombatView,
    CreatureView,
    IntentView,
    PotionView,
)

_MAX_CHOICE_ROWS = 512

_CARD_TARGETED = {"AnyEnemy", "ANY_ENEMY", "RandomEnemy", "RANDOM_ENEMY"}
_CARD_UNTARGETED = {
    "Self",
    "SELF",
    "None",
    "NONE",
    "AllEnemies",
    "ALL_ENEMIES",
    "AllAllies",
    "ALL_ALLIES",
}
_CARD_ALLY = {"AnyAlly", "ANY_ALLY"}
_POTION_TARGETED = {"AnyEnemy", "ANY_ENEMY"}
_POTION_UNTARGETED = {
    "Self",
    "SELF",
    "AnyPlayer",
    "ANY_PLAYER",
    "AllEnemies",
    "ALL_ENEMIES",
}


def decision_from_bridge(
    payload: dict[str, Any],
    *,
    episode_id: str | None = None,
    base_state: CombatView | None = None,
) -> CombatDecision:
    """Build a decision from one bridge message.

    ``ref`` wins when the message carries one. Otherwise card and enemy refs
    are ``bridge:card:{zone}:{index}:{type_id}`` and
    ``bridge:enemy:{index}:{monster_id}``. ``base_state`` supplies creature
    facts for a bare ``card_select``.
    """

    message = _message(payload)
    if message.get("type") == "card_select":
        return _from_card_select(message, episode_id, base_state)
    return _from_combat_action(message, episode_id)


def to_client_payload(view: CombatView, action) -> dict[str, object]:
    """Wire dict for ``STS2GameClient``. Indexes are resolved from this view."""

    return bridge_wire(view, normalize_action(action, view))


def _from_combat_action(message: dict[str, Any], episode_id: str | None) -> CombatDecision:
    player_raw = message.get("player")
    if not isinstance(player_raw, dict):
        state = CombatView(
            source="bridge",
            episode_id=episode_id,
            player=_placeholder_player(),
            relics=None,
        )
        return CombatDecision(
            state=state,
            legal_actions=(LegalAction(action=EndTurn(), summary="End turn"),),
        )
    state = _combat_view(message, player_raw, episode_id)
    return CombatDecision(state=state, legal_actions=dedupe_legal(_combat_rows(message, state)))


def _from_card_select(
    message: dict[str, Any],
    episode_id: str | None,
    base_state: CombatView | None,
) -> CombatDecision:
    choice = _choice_view(message)
    rows = _choice_rows(choice)
    if base_state is None:
        state = CombatView(
            source="bridge",
            episode_id=episode_id,
            player=_placeholder_player(),
            relics=None,
            choice=choice,
        )
    else:
        state = replace(
            base_state,
            source="bridge",
            episode_id=episode_id or base_state.episode_id,
            choice=choice,
        )
    return CombatDecision(state=state, legal_actions=dedupe_legal(rows))


def _combat_view(message: dict[str, Any], player: dict[str, Any], episode_id: str | None) -> CombatView:
    hand = tuple(
        _card_view(card, "hand", index)
        for index, card in enumerate(message.get("hand") or ())
        if isinstance(card, dict)
    )
    enemies = tuple(
        _enemy_view(enemy, index)
        for index, enemy in enumerate(message.get("enemies") or ())
        if isinstance(enemy, dict)
    )
    potion_raw = _potion_dicts(message)
    potions = tuple(_potion_view(potion, index) for index, potion in enumerate(potion_raw))
    return CombatView(
        source="bridge",
        episode_id=episode_id,
        round_number=_optional_int(message, "round"),
        player=_player_view(player),
        energy=_optional_int(player, "energy"),
        max_energy=_optional_int(player, "max_energy"),
        stars=_optional_int(player, "stars"),
        hand=hand,
        draw_count=_optional_int(message, "draw_pile_count"),
        discard_count=_optional_int(message, "discard_pile_count"),
        exhaust_count=_optional_int(message, "exhaust_pile_count"),
        draw_ids=_id_tuple(message, "draw_pile"),
        discard_ids=_id_tuple(message, "discard_pile"),
        potions=potions,
        relics=_id_tuple(message, "relics"),
        orbs=tuple(str(orb) for orb in message.get("orbs") or ()) if "orbs" in message else (),
        enemies=enemies,
    )


def _combat_rows(message: dict[str, Any], state: CombatView) -> list[LegalAction]:
    rows: list[LegalAction] = [LegalAction(action=EndTurn(), summary="End turn")]
    energy = state.energy or 0
    alive = [enemy for enemy in state.enemies if enemy.is_alive]
    for card in state.hand:
        if not _card_is_legal(card, energy):
            continue
        target = card.target or "Self"
        if target in _CARD_UNTARGETED:
            rows.append(_play_row(card, None, None))
        elif target in _CARD_TARGETED:
            for enemy in alive:
                rows.append(_play_row(card, enemy.ref, enemy.type_id))
        elif target in _CARD_ALLY:
            for ally in state.allies:
                rows.append(_play_row(card, ally.ref, ally.type_id))
    for raw, potion in zip(_potion_dicts(message), state.potions, strict=False):
        if not _potion_is_legal(raw, potion):
            continue
        target = potion.target or "Self"
        requires_target = bool(raw.get("requires_target", False))
        if requires_target or target in _POTION_TARGETED:
            for enemy in alive:
                rows.append(_use_row(potion, enemy.ref, enemy.type_id))
        elif target in _POTION_UNTARGETED:
            rows.append(_use_row(potion, None, None))
    return rows


def _choice_view(message: dict[str, Any]) -> ChoiceView:
    min_select = int(message.get("min_select", 1))
    max_select = int(message.get("max_select", min_select))
    cards = tuple(
        _card_view(card, "choice", index)
        for index, card in enumerate(message.get("cards") or ())
        if isinstance(card, dict)
    )
    return ChoiceView(
        kind="card_select",
        prompt=str(message.get("prompt") or ""),
        source_pile=message.get("source_pile"),
        cards=cards,
        min_select=min_select,
        max_select=max_select,
        can_confirm=False,
        can_skip=bool(message.get("can_skip", min_select <= 0)),
    )


def _choice_rows(choice: ChoiceView) -> list[LegalAction]:
    rows: list[LegalAction] = []
    if choice.can_skip:
        rows.append(
            LegalAction(
                action=SkipSelection(),
                summary="Skip selection",
                prompt=choice.prompt or None,
                source_pile=choice.source_pile,
            )
        )
    if choice.max_select <= 0 or not choice.cards:
        return rows
    low = 1 if choice.min_select <= 0 else choice.min_select
    emitted = 0
    for size in range(low, choice.max_select + 1):
        for combo in itertools.combinations(range(len(choice.cards)), size):
            refs = tuple(choice.cards[index].ref for index in combo)
            names = ", ".join(choice.cards[index].type_id for index in combo)
            rows.append(
                LegalAction(
                    action=SelectCards(card_refs=refs),
                    summary=f"Choose {names}",
                    prompt=choice.prompt or None,
                    source_pile=choice.source_pile,
                    zone_index=combo[0] if len(combo) == 1 else None,
                )
            )
            emitted += 1
            if emitted >= _MAX_CHOICE_ROWS:
                return rows
    return rows


def _card_is_legal(card: CardView, energy: int) -> bool:
    if card.playable is not None:
        return bool(card.playable)
    cost = 0 if card.cost is None else card.cost
    if cost < 0:
        return energy > 0
    return cost <= energy


def _potion_is_legal(raw: dict[str, Any], potion: PotionView) -> bool:
    if potion.can_use is False:
        return False
    usage = str(raw.get("usage") or "")
    return usage.upper() != "AUTOMATIC"


def _play_row(card: CardView, target_ref: str | None, target_name: str | None) -> LegalAction:
    summary = f"Play {card.type_id} from hand[{card.zone_index}]"
    if target_name is not None:
        summary += f" -> {target_name}"
    return LegalAction(
        action=PlayCard(card_ref=card.ref, target_ref=target_ref),
        summary=summary,
        energy_cost=card.cost,
        star_cost=card.star_cost,
        zone_index=card.zone_index,
    )


def _use_row(potion: PotionView, target_ref: str | None, target_name: str | None) -> LegalAction:
    summary = f"Use {potion.potion_id} from slot {potion.slot}"
    if target_name is not None:
        summary += f" -> {target_name}"
    return LegalAction(
        action=UsePotion(potion_ref=potion.ref, target_ref=target_ref),
        summary=summary,
        zone_index=potion.slot,
    )


def _player_view(player: dict[str, Any]) -> CreatureView:
    return CreatureView(
        ref=str(player["ref"]) if player.get("ref") else "bridge:player:0:player",
        type_id="player",
        hp=int(player["hp"]) if "hp" in player and player["hp"] is not None else 0,
        max_hp=int(player["max_hp"]) if "max_hp" in player and player["max_hp"] is not None else 1,
        block=int(player["block"]) if "block" in player and player["block"] is not None else 0,
        is_alive=bool(player.get("is_alive", True)),
        powers=_powers(player.get("powers")),
    )


def _placeholder_player() -> CreatureView:
    """A card-select payload has no creature. Callers that need HP pass ``base_state``."""

    return CreatureView(
        ref="bridge:player:0:player",
        type_id="player",
        hp=0,
        max_hp=0,
        block=0,
        is_alive=False,
    )


def _enemy_view(enemy: dict[str, Any], index: int) -> CreatureView:
    type_id = str(enemy.get("id") or "UNKNOWN")
    return CreatureView(
        ref=str(enemy["ref"]) if enemy.get("ref") else f"bridge:enemy:{index}:{type_id}",
        type_id=type_id,
        zone_index=index,
        hp=int(enemy["hp"]) if "hp" in enemy and enemy["hp"] is not None else 0,
        max_hp=int(enemy["max_hp"]) if "max_hp" in enemy and enemy["max_hp"] is not None else 1,
        block=int(enemy["block"]) if "block" in enemy and enemy["block"] is not None else 0,
        is_alive=bool(enemy.get("is_alive", False)),
        powers=_powers(enemy.get("powers")),
        intents=_intents(enemy),
    )


def _card_view(card: dict[str, Any], zone: str, index: int) -> CardView:
    type_id = str(card.get("id") or "UNKNOWN")
    return CardView(
        ref=str(card["ref"]) if card.get("ref") else f"bridge:card:{zone}:{index}:{type_id}",
        type_id=type_id,
        zone=zone,
        zone_index=index,
        cost=_optional_int(card, "cost"),
        star_cost=_optional_int(card, "star_cost"),
        card_type=None if card.get("type") is None else str(card.get("type")),
        target=None if card.get("target") is None else str(card.get("target")),
        upgraded=bool(card.get("upgraded", False)),
        playable=card.get("playable") if "playable" in card else None,
        base_damage=_optional_int(card, "base_damage"),
        base_block=_optional_int(card, "base_block"),
        keywords=_keywords(card),
        enchantments=_enchantments(card),
    )


def _potion_view(potion: dict[str, Any], index: int) -> PotionView:
    slot = int(potion.get("slot", index))
    potion_id = str(potion.get("id") or "UNKNOWN")
    target = potion.get("target", potion.get("target_type"))
    return PotionView(
        ref=str(potion["ref"]) if potion.get("ref") else f"bridge:potion:{slot}:{potion_id}",
        slot=slot,
        potion_id=potion_id,
        target=None if target is None else str(target),
        can_use=potion.get("can_use") if "can_use" in potion else None,
    )


def _intents(enemy: dict[str, Any]) -> tuple[IntentView, ...]:
    raw = enemy.get("intents")
    if isinstance(raw, list):
        views = tuple(
            _intent_view(item)
            for item in raw
            if isinstance(item, dict) and item.get("intent") is not None
        )
        if views:
            return views
    if "intent" not in enemy:
        return ()
    return (
        IntentView(
            intent=str(enemy.get("intent")),
            damage=_optional_int(enemy, "intent_damage"),
            hits=_optional_int(enemy, "intent_hits"),
        ),
    )


def _intent_view(item: dict[str, Any]) -> IntentView:
    return IntentView(
        intent=str(item.get("intent")),
        damage=_optional_int(item, "damage"),
        hits=_optional_int(item, "hits"),
    )


def _keywords(card: dict[str, Any]) -> tuple[str, ...]:
    raw = card.get("keywords")
    if not isinstance(raw, list):
        return ()
    return tuple(str(keyword) for keyword in raw if keyword is not None)


def _enchantments(card: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    raw = card.get("enchantments")
    if not isinstance(raw, list):
        return ()
    rows: list[tuple[str, int]] = []
    for item in raw:
        if isinstance(item, dict):
            name = str(item.get("id") or item.get("name") or "")
            if not name:
                continue
            amount = item.get("amount", 0)
            rows.append((name, 0 if amount is None else int(amount)))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            rows.append((str(item[0]), int(item[1])))
    return tuple(rows)


def _powers(raw: Any) -> tuple[tuple[str, int], ...]:
    rows: list[tuple[str, int]] = []
    for item in raw or ():
        if not isinstance(item, dict):
            continue
        name = str(item.get("id") or "")
        if not name:
            continue
        rows.append((name, int(item.get("amount") or 0)))
    return tuple(rows)


def _potion_dicts(message: dict[str, Any]) -> list[dict[str, Any]]:
    raw = message.get("potions")
    if raw is None and isinstance(message.get("player"), dict):
        raw = message["player"].get("potions")
    return [item for item in (raw or ()) if isinstance(item, dict)]


def _message(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("type") == "card_select":
        return payload
    nested = payload.get("combat_state")
    if isinstance(nested, dict):
        return nested
    return payload


def _optional_int(data: dict[str, Any], key: str) -> int | None:
    if key not in data or data[key] is None:
        return None
    return int(data[key])


def _id_tuple(data: dict[str, Any], key: str) -> tuple[str, ...] | None:
    if key not in data or data[key] is None:
        return None
    return tuple(str(item) for item in data[key])
