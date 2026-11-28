"""Stage 0 record and view tests. Loading a record does not build a combat."""

from __future__ import annotations

import json

import pytest

from sts2_env.agents import decision_from_dict, decision_to_dict
from sts2_env.agents.actions import EndTurn, PlayCard, SelectCards
from sts2_env.agents.decision import CombatDecision, LegalAction
from sts2_env.agents.view import CardView, ChoiceView, CombatView, CreatureView


def _card(ref: str, zone_index: int, *, zone: str = "hand") -> CardView:
    return CardView(
        ref=ref,
        type_id="STRIKE_IRONCLAD",
        zone=zone,
        zone_index=zone_index,
        cost=1,
        card_type="ATTACK",
        target="ANY_ENEMY",
        base_damage=6,
    )


def _decision() -> CombatDecision:
    first = _card("sim:card:12", 0)
    second = _card("sim:card:13", 1)
    enemy = CreatureView(
        ref="sim:enemy:0",
        type_id="JAW_WORM",
        zone_index=0,
        hp=30,
        max_hp=30,
        block=0,
        is_alive=True,
        intents=(),
    )
    state = CombatView(
        source="simulator",
        episode_id="gym-123",
        round_number=1,
        player=CreatureView(
            ref="sim:player:1",
            type_id="player",
            hp=70,
            max_hp=70,
            block=0,
            is_alive=True,
        ),
        energy=3,
        max_energy=3,
        stars=0,
        hand=(first, second),
        draw_count=5,
        discard_count=0,
        exhaust_count=0,
        draw_ids=("STRIKE_IRONCLAD",),
        discard_ids=(),
        relics=(),
        enemies=(enemy,),
        choice=ChoiceView(
            kind="card_select",
            prompt="Discard",
            source_pile="hand",
            cards=(first, second),
            min_select=2,
            max_select=2,
        ),
    )
    return CombatDecision(
        state=state,
        legal_actions=(
            LegalAction(action=EndTurn(), summary="End turn"),
            LegalAction(
                action=PlayCard(card_ref=first.ref, target_ref=enemy.ref),
                summary="Play STRIKE_IRONCLAD from hand[0] -> JAW_WORM",
                energy_cost=1,
                star_cost=0,
                zone_index=0,
            ),
            LegalAction(
                action=PlayCard(card_ref=second.ref, target_ref=None),
                summary="Play STRIKE_IRONCLAD from hand[1]",
                energy_cost=1,
                star_cost=0,
                zone_index=1,
            ),
        ),
    )


def _keys(value: object):
    if isinstance(value, dict):
        yield from value
        for child in value.values():
            yield from _keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _keys(child)


def test_decision_record_round_trips_duplicate_card_types_without_a_simulator() -> None:
    decision = _decision()
    chosen = PlayCard(card_ref="sim:card:12", target_ref="sim:enemy:0")
    payload = decision_to_dict(
        decision,
        chosen=chosen,
        decision_index=4,
        agent="random",
        annotations={"hand_index": 0, "gym_action": 11},
    )
    restored = decision_from_dict(json.loads(json.dumps(payload)))

    assert restored.chosen == chosen
    assert restored.state.hand[0].type_id == restored.state.hand[1].type_id
    assert restored.state.hand[0].ref == "sim:card:12"
    assert restored.state.hand[1].ref == "sim:card:13"
    assert restored.legal_actions[2].action == PlayCard(card_ref="sim:card:13", target_ref=None)
    assert payload["legal_actions"][2]["action"]["target_ref"] is None
    assert payload["schema"] == "combat_decision"
    assert payload["schema_version"] == 1
    assert "hand_index" not in payload["chosen"]
    assert "gym_action" not in payload["chosen"]
    keys = set(_keys(payload))
    assert "op" not in keys
    assert "choice_indexes" not in keys


def test_select_cards_permutation_is_stored_in_choice_order() -> None:
    decision = _decision()
    payload = decision_to_dict(
        decision,
        chosen=SelectCards(card_refs=("sim:card:13", "sim:card:12")),
        decision_index=1,
    )
    assert payload["chosen"] == {
        "kind": "select_cards",
        "card_refs": ["sim:card:12", "sim:card:13"],
    }
    restored = decision_from_dict(payload)
    assert restored.chosen == SelectCards(card_refs=("sim:card:12", "sim:card:13"))


def test_record_reader_ignores_unknown_keys_and_rejects_a_new_version() -> None:
    decision = _decision()
    payload = decision_to_dict(decision, chosen=EndTurn(), decision_index=0)
    payload["future_field"] = {"keep": True}
    restored = decision_from_dict(payload)
    assert restored.chosen == EndTurn()

    payload["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        decision_from_dict(payload)


def test_annotations_cannot_carry_a_command() -> None:
    decision = _decision()
    with pytest.raises(ValueError, match="command"):
        decision_to_dict(decision, chosen=EndTurn(), decision_index=0, annotations={"op": "play_card"})


def test_canonical_types_have_no_feature_vector_or_action_id() -> None:
    assert "features" not in CombatView.__dataclass_fields__
    assert "id" not in LegalAction.__dataclass_fields__
    assert "allies" in CombatView.__dataclass_fields__
