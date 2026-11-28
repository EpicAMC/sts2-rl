"""Decision log schema version 1.

A record round-trips without a simulator, a socket, or a gym env. Annotations
are not identity. Command fields are not part of the record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    SkipSelection,
    UsePotion,
)
from sts2_env.agents.decision import CombatDecision, LegalAction, normalize_action
from sts2_env.agents.view import (
    CardView,
    ChoiceView,
    CombatView,
    CreatureView,
    IntentView,
    PotionView,
)

SCHEMA = "combat_decision"
SCHEMA_VERSION = 1
# Card names in this tree follow the 0.111.1 content port (Scare became Sidestep).
# The architecture note's example string "0.107.1" is the pre-port universe.
SIMULATOR_CONTENT_REVISION = "0.111.1"

_BANNED_ANNOTATION_KEYS = frozenset({"op", "choice_indexes"})
_BANNED_CHOSEN_KEYS = frozenset(
    {"hand_index", "target_index", "gym_action", "card_index", "slot", "op", "choice_indexes"}
)


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    episode_id: str
    decision_index: int
    source: str
    content_revision: str
    state: CombatView
    legal_actions: tuple[LegalAction, ...]
    chosen: CombatAction
    agent: str | None = None
    annotations: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @property
    def decision(self) -> CombatDecision:
        return CombatDecision(state=self.state, legal_actions=self.legal_actions)


def decision_to_dict(
    decision: CombatDecision,
    *,
    chosen: CombatAction,
    decision_index: int,
    agent: str | None = None,
    content_revision: str = SIMULATOR_CONTENT_REVISION,
    annotations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one decision. ``chosen`` is normalized into choice-list order."""

    if decision.state.episode_id is None:
        raise ValueError("episode_id is required on a decision record")
    notes = dict(annotations or {})
    banned = _BANNED_ANNOTATION_KEYS.intersection(notes)
    if banned:
        raise ValueError(f"annotations are not a command: {sorted(banned)}")
    chosen = normalize_action(chosen, decision.state)
    payload = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "content_revision": content_revision,
        "episode_id": decision.state.episode_id,
        "decision_index": decision_index,
        "source": decision.state.source,
        "agent": agent,
        "state": _view_to_dict(decision.state),
        "legal_actions": [_legal_to_dict(row) for row in decision.legal_actions],
        "chosen": _action_to_dict(chosen),
        "annotations": notes,
    }
    chosen_banned = _BANNED_CHOSEN_KEYS.intersection(payload["chosen"])
    if chosen_banned:
        raise ValueError(f"chosen action contains an execution field: {sorted(chosen_banned)}")
    return payload


def decision_from_dict(payload: dict[str, Any]) -> DecisionRecord:
    """Rebuild a decision and its chosen action. Unknown keys are ignored."""

    schema = payload.get("schema")
    if schema != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA!r}, got {schema!r}")
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version!r}")
    for key in ("content_revision", "episode_id", "decision_index", "source", "state", "legal_actions", "chosen"):
        if key not in payload:
            raise ValueError(f"decision record is missing {key}")
    state = _view_from_dict(payload["state"])
    if state.episode_id is None:
        state = _with_episode(state, str(payload["episode_id"]), str(payload["source"]))
    legal = tuple(_legal_from_dict(row) for row in payload["legal_actions"])
    chosen = normalize_action(_action_from_dict(payload["chosen"]), state)
    return DecisionRecord(
        episode_id=str(payload["episode_id"]),
        decision_index=int(payload["decision_index"]),
        source=str(payload["source"]),
        content_revision=str(payload["content_revision"]),
        state=state,
        legal_actions=legal,
        chosen=chosen,
        agent=None if payload.get("agent") is None else str(payload["agent"]),
        annotations=dict(payload.get("annotations") or {}),
        schema_version=SCHEMA_VERSION,
    )


def _with_episode(state: CombatView, episode_id: str, source: str) -> CombatView:
    from dataclasses import replace

    return replace(state, episode_id=episode_id, source=source)  # type: ignore[arg-type]


def _action_to_dict(action: CombatAction) -> dict[str, Any]:
    if isinstance(action, EndTurn):
        return {"kind": "end_turn"}
    if isinstance(action, PlayCard):
        return {"kind": "play_card", "card_ref": action.card_ref, "target_ref": action.target_ref}
    if isinstance(action, UsePotion):
        return {"kind": "use_potion", "potion_ref": action.potion_ref, "target_ref": action.target_ref}
    if isinstance(action, SelectCards):
        return {"kind": "select_cards", "card_refs": list(action.card_refs)}
    if isinstance(action, ConfirmSelection):
        return {"kind": "confirm_selection"}
    if isinstance(action, SkipSelection):
        return {"kind": "skip_selection"}
    raise TypeError(f"unknown combat action {action!r}")


def _action_from_dict(data: dict[str, Any]) -> CombatAction:
    kind = data.get("kind")
    if kind == "end_turn":
        return EndTurn()
    if kind == "play_card":
        return PlayCard(card_ref=str(data["card_ref"]), target_ref=_optional_str(data, "target_ref"))
    if kind == "use_potion":
        return UsePotion(potion_ref=str(data["potion_ref"]), target_ref=_optional_str(data, "target_ref"))
    if kind == "select_cards":
        return SelectCards(card_refs=tuple(str(ref) for ref in data.get("card_refs") or ()))
    if kind == "confirm_selection":
        return ConfirmSelection()
    if kind == "skip_selection":
        return SkipSelection()
    raise ValueError(f"unknown combat action kind {kind!r}")


def _legal_to_dict(row: LegalAction) -> dict[str, Any]:
    return {
        "action": _action_to_dict(row.action),
        "energy_cost": row.energy_cost,
        "star_cost": row.star_cost,
        "source_pile": row.source_pile,
        "prompt": row.prompt,
        "zone_index": row.zone_index,
        "summary": row.summary,
    }


def _legal_from_dict(data: dict[str, Any]) -> LegalAction:
    return LegalAction(
        action=_action_from_dict(data["action"]),
        summary=str(data.get("summary") or ""),
        energy_cost=_optional_int(data, "energy_cost"),
        star_cost=_optional_int(data, "star_cost"),
        source_pile=_optional_str(data, "source_pile"),
        prompt=_optional_str(data, "prompt"),
        zone_index=_optional_int(data, "zone_index"),
    )


def _view_to_dict(view: CombatView) -> dict[str, Any]:
    return {
        "source": view.source,
        "episode_id": view.episode_id,
        "round_number": view.round_number,
        "player": _creature_to_dict(view.player),
        "energy": view.energy,
        "max_energy": view.max_energy,
        "stars": view.stars,
        "hand": [_card_to_dict(card) for card in view.hand],
        "draw_count": view.draw_count,
        "discard_count": view.discard_count,
        "exhaust_count": view.exhaust_count,
        "draw_ids": None if view.draw_ids is None else list(view.draw_ids),
        "discard_ids": None if view.discard_ids is None else list(view.discard_ids),
        "potions": [_potion_to_dict(potion) for potion in view.potions],
        "relics": None if view.relics is None else list(view.relics),
        "orbs": list(view.orbs),
        "allies": [_creature_to_dict(ally) for ally in view.allies],
        "enemies": [_creature_to_dict(enemy) for enemy in view.enemies],
        "choice": None if view.choice is None else _choice_to_dict(view.choice),
    }


def _view_from_dict(data: dict[str, Any]) -> CombatView:
    source = data.get("source")
    if source not in ("simulator", "bridge"):
        raise ValueError(f"unknown combat source {source!r}")
    return CombatView(
        source=source,
        episode_id=_optional_str(data, "episode_id"),
        round_number=_optional_int(data, "round_number"),
        player=_creature_from_dict(data["player"]),
        energy=_optional_int(data, "energy"),
        max_energy=_optional_int(data, "max_energy"),
        stars=_optional_int(data, "stars"),
        hand=tuple(_card_from_dict(card) for card in data.get("hand") or ()),
        draw_count=_optional_int(data, "draw_count"),
        discard_count=_optional_int(data, "discard_count"),
        exhaust_count=_optional_int(data, "exhaust_count"),
        draw_ids=_optional_str_tuple(data, "draw_ids"),
        discard_ids=_optional_str_tuple(data, "discard_ids"),
        potions=tuple(_potion_from_dict(potion) for potion in data.get("potions") or ()),
        relics=_optional_str_tuple(data, "relics"),
        orbs=tuple(str(orb) for orb in data.get("orbs") or ()),
        allies=tuple(_creature_from_dict(ally) for ally in data.get("allies") or ()),
        enemies=tuple(_creature_from_dict(enemy) for enemy in data.get("enemies") or ()),
        choice=None if data.get("choice") is None else _choice_from_dict(data["choice"]),
    )


def _card_to_dict(card: CardView) -> dict[str, Any]:
    return {
        "ref": card.ref,
        "type_id": card.type_id,
        "zone": card.zone,
        "zone_index": card.zone_index,
        "cost": card.cost,
        "star_cost": card.star_cost,
        "card_type": card.card_type,
        "target": card.target,
        "upgraded": card.upgraded,
        "playable": card.playable,
        "base_damage": card.base_damage,
        "base_block": card.base_block,
        "keywords": list(card.keywords),
        "enchantments": [[name, amount] for name, amount in card.enchantments],
    }


def _card_from_dict(data: dict[str, Any]) -> CardView:
    return CardView(
        ref=str(data["ref"]),
        type_id=str(data["type_id"]),
        zone=_optional_str(data, "zone"),
        zone_index=_optional_int(data, "zone_index"),
        cost=_optional_int(data, "cost"),
        star_cost=_optional_int(data, "star_cost"),
        card_type=_optional_str(data, "card_type"),
        target=_optional_str(data, "target"),
        upgraded=bool(data.get("upgraded", False)),
        playable=data.get("playable") if "playable" in data else None,
        base_damage=_optional_int(data, "base_damage"),
        base_block=_optional_int(data, "base_block"),
        keywords=tuple(str(keyword) for keyword in data.get("keywords") or ()),
        enchantments=tuple(
            (str(name), int(amount)) for name, amount in data.get("enchantments") or ()
        ),
    )


def _creature_to_dict(creature: CreatureView) -> dict[str, Any]:
    return {
        "ref": creature.ref,
        "type_id": creature.type_id,
        "zone_index": creature.zone_index,
        "hp": creature.hp,
        "max_hp": creature.max_hp,
        "block": creature.block,
        "is_alive": creature.is_alive,
        "powers": [[name, amount] for name, amount in creature.powers],
        "intents": [
            {"intent": intent.intent, "damage": intent.damage, "hits": intent.hits}
            for intent in creature.intents
        ],
    }


def _creature_from_dict(data: dict[str, Any]) -> CreatureView:
    return CreatureView(
        ref=str(data["ref"]),
        type_id=str(data["type_id"]),
        zone_index=_optional_int(data, "zone_index"),
        hp=int(data["hp"]),
        max_hp=int(data["max_hp"]),
        block=int(data["block"]),
        is_alive=bool(data["is_alive"]),
        powers=tuple((str(name), int(amount)) for name, amount in data.get("powers") or ()),
        intents=tuple(
            IntentView(
                intent=str(item["intent"]),
                damage=_optional_int(item, "damage"),
                hits=_optional_int(item, "hits"),
            )
            for item in data.get("intents") or ()
        ),
    )


def _potion_to_dict(potion: PotionView) -> dict[str, Any]:
    return {
        "ref": potion.ref,
        "slot": potion.slot,
        "potion_id": potion.potion_id,
        "target": potion.target,
        "can_use": potion.can_use,
    }


def _potion_from_dict(data: dict[str, Any]) -> PotionView:
    return PotionView(
        ref=str(data["ref"]),
        slot=int(data["slot"]),
        potion_id=str(data["potion_id"]),
        target=_optional_str(data, "target"),
        can_use=data.get("can_use") if "can_use" in data else None,
    )


def _choice_to_dict(choice: ChoiceView) -> dict[str, Any]:
    return {
        "kind": choice.kind,
        "prompt": choice.prompt,
        "source_pile": choice.source_pile,
        "cards": [_card_to_dict(card) for card in choice.cards],
        "min_select": choice.min_select,
        "max_select": choice.max_select,
        "selected": list(choice.selected),
        "can_confirm": choice.can_confirm,
        "can_skip": choice.can_skip,
    }


def _choice_from_dict(data: dict[str, Any]) -> ChoiceView:
    kind = data.get("kind")
    if kind != "card_select":
        raise ValueError(f"unsupported choice kind {kind!r}")
    return ChoiceView(
        kind="card_select",
        prompt=str(data.get("prompt") or ""),
        source_pile=_optional_str(data, "source_pile"),
        cards=tuple(_card_from_dict(card) for card in data.get("cards") or ()),
        min_select=int(data.get("min_select", 1)),
        max_select=int(data.get("max_select", 1)),
        selected=tuple(str(ref) for ref in data.get("selected") or ()),
        can_confirm=bool(data.get("can_confirm", False)),
        can_skip=bool(data.get("can_skip", False)),
    )


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    return str(value)


def _optional_int(data: dict[str, Any], key: str) -> int | None:
    if key not in data or data[key] is None:
        return None
    return int(data[key])


def _optional_str_tuple(data: dict[str, Any], key: str) -> tuple[str, ...] | None:
    if key not in data or data[key] is None:
        return None
    return tuple(str(item) for item in data[key])
