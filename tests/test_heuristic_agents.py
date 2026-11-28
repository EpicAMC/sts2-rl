"""One-step overblock and underblock agents on simulator and bridge views."""

from __future__ import annotations

import random

import pytest

import sts2_env.potions.all  # noqa: F401
from agents.minimum_overblock_agent import MinimumOverblockAgent
from agents.minimum_underblock_agent import MinimumUnderblockAgent
from agents.valuation import evaluate_decision, unblocked_incoming
from sts2_env.agents.actions import EndTurn, PlayCard, SelectCards, SkipSelection, UsePotion
from sts2_env.agents.adapters import apply, decision_from_combat
from sts2_env.agents.decision import CombatDecision, LegalAction
from sts2_env.agents.play import play_combat
from sts2_env.agents.view import CardView, ChoiceView, CombatView, CreatureView, IntentView, PotionView
from sts2_env.cards import base as card_base
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CardId, CombatSide, PowerId
from sts2_env.core.rng import Rng
from sts2_env.monsters.intents import attack_intent, defend_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState


class _ExplodingRng(random.Random):
    def random(self) -> float:
        raise AssertionError("randomness_coefficient 0 must not draw")

    def choice(self, seq):
        raise AssertionError("randomness_coefficient 0 must not draw")


def _combat(hand: list, enemy_hp: int, intent) -> CombatState:
    combat = CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[],
        rng_seed=1,
        character_id="Ironclad",
    )
    combat.hand = hand
    combat.energy = 3
    move = MoveState("HIT", lambda _combat: None, [intent], follow_up_id="HIT")
    enemy = Creature(max_hp=enemy_hp, current_hp=enemy_hp, side=CombatSide.ENEMY, monster_id="JAW_WORM")
    combat.add_enemy(enemy, MonsterAI({move.state_id: move}, move.state_id, Rng(1)))
    return combat


def _decision(combat: CombatState) -> CombatDecision:
    return decision_from_combat(combat, episode_id="heuristic-test")


def _played_ref(action) -> str | None:
    if isinstance(action, PlayCard):
        return action.card_ref
    return None


def _view(
    *,
    source: str = "simulator",
    damage: int = 2,
    hits: int = 1,
    enemy_powers: tuple[tuple[str, int], ...] = (),
    player_powers: tuple[tuple[str, int], ...] = (),
    player_block: int = 0,
    hand: tuple[CardView, ...] = (),
    potions: tuple[PotionView, ...] = (),
    legal: tuple[LegalAction, ...] = (),
) -> CombatDecision:
    player = CreatureView(
        ref="sim:player:0",
        type_id="IRONCLAD",
        hp=70,
        max_hp=70,
        block=player_block,
        is_alive=True,
        powers=player_powers,
    )
    enemy = CreatureView(
        ref="sim:enemy:1",
        type_id="JAW_WORM",
        hp=40,
        max_hp=40,
        block=0,
        is_alive=True,
        powers=enemy_powers,
        intents=(IntentView(intent="ATTACK", damage=damage, hits=hits),),
    )
    return CombatDecision(
        state=CombatView(source=source, player=player, energy=3, hand=hand, potions=potions, enemies=(enemy,)),
        legal_actions=legal,
    )


def _defend_card() -> CardView:
    return CardView(
        ref="sim:card:defend",
        type_id="DEFEND_IRONCLAD",
        cost=1,
        card_type="SKILL",
        target="SELF",
        base_block=5,
    )


def _defend_decision(**kwargs) -> CombatDecision:
    card = kwargs.pop("card", _defend_card())
    legal = (
        LegalAction(PlayCard(card_ref=card.ref), "", energy_cost=card.cost),
        LegalAction(EndTurn(), ""),
    )
    return _view(hand=(card,), legal=legal, **kwargs)


def test_overblock_skips_a_defend_that_wastes_at_least_half_its_block() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, strike], enemy_hp=40, intent=attack_intent(2))
    action = MinimumOverblockAgent().act(_decision(combat))
    assert _played_ref(action) == f"sim:card:{strike.instance_id}"


def test_overblock_plays_defend_when_more_than_half_the_block_is_used() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, strike], enemy_hp=40, intent=attack_intent(3))
    action = MinimumOverblockAgent().act(_decision(combat))
    assert _played_ref(action) == f"sim:card:{defend.instance_id}"


def test_underblock_plays_the_wasteful_defend_before_the_strike() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, strike], enemy_hp=40, intent=attack_intent(2))
    action = MinimumUnderblockAgent().act(_decision(combat))
    assert _played_ref(action) == f"sim:card:{defend.instance_id}"


def test_simulator_strength_is_part_of_incoming_damage() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    bare = _combat([defend], enemy_hp=40, intent=attack_intent(1))
    armed = _combat([defend], enemy_hp=40, intent=attack_intent(1))
    armed.enemies[0].apply_power(PowerId.STRENGTH, 2)

    assert unblocked_incoming(_decision(bare).state) == 1
    assert isinstance(MinimumOverblockAgent().act(_decision(bare)), EndTurn)
    assert unblocked_incoming(_decision(armed).state) == 3
    assert isinstance(MinimumOverblockAgent().act(_decision(armed)), PlayCard)


def test_bridge_intent_damage_is_already_modified() -> None:
    decision = _defend_decision(source="bridge", damage=2, enemy_powers=(("STRENGTH", 5),))
    assert unblocked_incoming(decision.state) == 2
    assert isinstance(MinimumOverblockAgent().act(decision), EndTurn)
    assert isinstance(MinimumUnderblockAgent().act(decision), PlayCard)


def test_bridge_and_simulator_agree_when_the_reported_hit_is_the_base_hit() -> None:
    simulator = _defend_decision(source="simulator", damage=8)
    bridge = _defend_decision(source="bridge", damage=8)
    assert MinimumOverblockAgent().act(simulator) == MinimumOverblockAgent().act(bridge)
    assert isinstance(MinimumOverblockAgent().act(simulator), PlayCard)


def test_neutralize_weak_counts_as_block() -> None:
    card = create_card(CardId.NEUTRALIZE)
    combat = _combat([card], enemy_hp=40, intent=attack_intent(8))
    decision = _decision(combat)
    score = evaluate_decision(decision)[0]
    assert score.effective_block == 2
    assert score.total_defensive_value == 2
    assert score.expected_damage == 3
    assert score.damage_efficiency == score.expected_damage
    assert isinstance(MinimumOverblockAgent().act(decision), PlayCard)


def test_cloak_and_dagger_adds_one_shiv_of_damage() -> None:
    card = create_card(CardId.CLOAK_AND_DAGGER)
    combat = _combat([card], enemy_hp=40, intent=defend_intent())
    decision = _decision(combat)
    score = evaluate_decision(decision)[0]
    assert score.total_defensive_value == 6
    assert score.expected_damage == 4
    assert isinstance(MinimumOverblockAgent().act(decision), PlayCard)


def test_dash_is_scored_as_both_block_and_damage() -> None:
    card = create_card(CardId.DASH)
    combat = _combat([card], enemy_hp=40, intent=attack_intent(4))
    decision = _decision(combat)
    score = next(score for score in evaluate_decision(decision) if isinstance(score.action, PlayCard))
    assert score.total_defensive_value == 10
    assert score.effective_block == 4
    assert score.expected_damage == 10
    assert isinstance(MinimumOverblockAgent().act(decision), PlayCard)
    assert isinstance(MinimumUnderblockAgent().act(decision), PlayCard)


def test_blade_dance_is_preferred_to_strike_for_its_shivs() -> None:
    blades = create_card(CardId.BLADE_DANCE)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([blades, strike], enemy_hp=80, intent=defend_intent())
    decision = _decision(combat)
    scores = {score.action.card_ref: score for score in evaluate_decision(decision) if isinstance(score.action, PlayCard)}
    assert scores[f"sim:card:{blades.instance_id}"].expected_damage == 12
    assert _played_ref(MinimumOverblockAgent().act(decision)) == f"sim:card:{blades.instance_id}"
    assert _played_ref(MinimumUnderblockAgent().act(decision)) == f"sim:card:{blades.instance_id}"


def test_frail_and_dexterity_change_block_from_the_current_view() -> None:
    frail = _defend_decision(damage=10, player_powers=(("FRAIL", 1),))
    dexterity = _defend_decision(damage=10, player_powers=(("DEXTERITY", 2),))
    frail_score = evaluate_decision(frail)[0]
    dexterity_score = evaluate_decision(dexterity)[0]
    assert frail_score.effective_block == 3
    assert frail_score.total_defensive_value == 3
    assert dexterity_score.effective_block == 7
    assert dexterity_score.total_defensive_value == 7


def test_block_potion_outranks_defend_when_it_prevents_more_per_cost() -> None:
    card = _defend_card()
    potion = PotionView(ref="sim:potion:0:BlockPotion", slot=0, potion_id="BlockPotion", target="SELF")
    decision = _view(
        damage=10,
        hand=(card,),
        potions=(potion,),
        legal=(
            LegalAction(PlayCard(card_ref=card.ref), "", energy_cost=1),
            LegalAction(UsePotion(potion_ref=potion.ref), ""),
            LegalAction(EndTurn(), ""),
        ),
    )
    assert isinstance(MinimumUnderblockAgent().act(decision), UsePotion)
    assert isinstance(MinimumOverblockAgent().act(decision), UsePotion)


def test_zero_randomness_does_not_draw_and_repeats() -> None:
    decision = _defend_decision(damage=8)
    agent = MinimumOverblockAgent(randomness_coefficient=0.0, rng=_ExplodingRng())
    first = agent.act(decision)
    second = agent.act(decision)
    assert first == second
    assert isinstance(first, PlayCard)


def test_full_randomness_draws_a_uniform_legal_action() -> None:
    decision = _defend_decision(damage=8)
    mirror = random.Random(0)
    expected = mirror.choice([row.action for row in decision.legal_actions])
    agent = MinimumUnderblockAgent(randomness_coefficient=1.0, rng=random.Random(0))
    assert agent.act(decision) == expected


def test_randomness_coefficient_outside_the_unit_interval_is_rejected() -> None:
    with pytest.raises(ValueError, match="0 and 1"):
        MinimumOverblockAgent(randomness_coefficient=-0.01)
    with pytest.raises(ValueError, match="0 and 1"):
        MinimumUnderblockAgent(randomness_coefficient=1.01)


def test_scoring_does_not_advance_the_card_instance_counter() -> None:
    card = create_card(CardId.NEUTRALIZE)
    combat = _combat([card], enemy_hp=20, intent=attack_intent(4))
    decision = _decision(combat)
    before = card_base._next_instance_id
    MinimumOverblockAgent().act(decision)
    MinimumUnderblockAgent().act(decision)
    assert card_base._next_instance_id == before


def test_a_card_menu_selects_the_first_minimum_and_can_skip() -> None:
    first = CardView(ref="sim:card:1", type_id="STRIKE_IRONCLAD")
    second = CardView(ref="sim:card:2", type_id="DEFEND_IRONCLAD")
    choice = ChoiceView(
        kind="card_select",
        prompt="Choose a hand card to discard",
        cards=(first, second),
        min_select=1,
        max_select=1,
    )
    player = CreatureView(ref="sim:player:0", type_id="IRONCLAD", hp=70, max_hp=70, block=0, is_alive=True)
    decision = CombatDecision(
        state=CombatView(source="bridge", player=player, choice=choice),
        legal_actions=(
            LegalAction(SelectCards(card_refs=(second.ref,)), ""),
            LegalAction(SelectCards(card_refs=(first.ref,)), ""),
        ),
    )
    assert MinimumOverblockAgent().act(decision) == SelectCards(card_refs=(first.ref,))

    skippable = CombatDecision(
        state=CombatView(
            source="simulator",
            player=player,
            choice=ChoiceView(
                kind="card_select",
                prompt="Choose a hand card to discard",
                cards=(first,),
                min_select=0,
                max_select=1,
                can_skip=True,
            ),
        ),
        legal_actions=(
            LegalAction(SelectCards(card_refs=(first.ref,)), ""),
            LegalAction(SkipSelection(), ""),
        ),
    )
    assert isinstance(MinimumUnderblockAgent().act(skippable), SkipSelection)


def test_play_combat_accepts_either_agent_for_a_lethal_strike() -> None:
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        strike = create_card(CardId.STRIKE_IRONCLAD)
        combat = _combat([strike], enemy_hp=1, intent=attack_intent(6))
        records = play_combat(combat, agent, episode_id="heuristic-kill")
        assert combat.is_over
        assert records
        assert isinstance(records[0].chosen, PlayCard)
        assert records[0].chosen.card_ref == f"sim:card:{strike.instance_id}"
