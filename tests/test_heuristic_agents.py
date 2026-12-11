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
from sts2_env.agents.policies.heuristic import HeuristicCombatAgent
from sts2_env.agents.view import CardView, ChoiceView, CombatView, CreatureView, IntentView, PotionView
from sts2_env.cards import base as card_base
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CardId, CombatSide, PowerId
from sts2_env.core.rng import Rng
from sts2_env.monsters.intents import attack_intent, defend_intent, strong_debuff_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState


class _ExplodingRng(random.Random):
    def random(self) -> float:
        raise AssertionError("randomness_coefficient 0 must not draw")

    def choice(self, seq):
        raise AssertionError("randomness_coefficient 0 must not draw")


def _add_foe(combat: CombatState, *, hp: int, intent, monster_id: str = "CULTIST") -> None:
    move = MoveState("HIT", lambda _combat: None, [intent], follow_up_id="HIT")
    enemy = Creature(max_hp=hp, current_hp=hp, side=CombatSide.ENEMY, monster_id=monster_id)
    combat.add_enemy(enemy, MonsterAI({move.state_id: move}, move.state_id, Rng(1)))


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
    enemy_hp: int = 40,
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
        hp=enemy_hp,
        max_hp=enemy_hp,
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


def test_a_debuff_with_no_damage_plays_a_strike() -> None:
    defends = [create_card(CardId.DEFEND_IRONCLAD) for _ in range(2)]
    strikes = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(3)]
    combat = _combat([*defends, *strikes], enemy_hp=40, intent=strong_debuff_intent())
    decision = _decision(combat)
    strike_refs = {f"sim:card:{card.instance_id}" for card in strikes}
    assert unblocked_incoming(decision.state) == 0
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        action = agent.act(decision)
        assert isinstance(action, PlayCard)
        assert action.card_ref in strike_refs


def test_underblock_plays_the_wasteful_defend_before_the_strike() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, strike], enemy_hp=40, intent=attack_intent(2))
    action = MinimumUnderblockAgent().act(_decision(combat))
    assert _played_ref(action) == f"sim:card:{defend.instance_id}"


def test_simulator_strength_is_part_of_incoming_damage() -> None:
    bare_defend = create_card(CardId.DEFEND_IRONCLAD)
    bare_strike = create_card(CardId.STRIKE_IRONCLAD)
    armed_defend = create_card(CardId.DEFEND_IRONCLAD)
    armed_strike = create_card(CardId.STRIKE_IRONCLAD)
    bare = _combat([bare_defend, bare_strike], enemy_hp=40, intent=attack_intent(1))
    armed = _combat([armed_defend, armed_strike], enemy_hp=40, intent=attack_intent(1))
    armed.enemies[0].apply_power(PowerId.STRENGTH, 2)

    assert unblocked_incoming(_decision(bare).state) == 1
    assert _played_ref(MinimumOverblockAgent().act(_decision(bare))) == f"sim:card:{bare_strike.instance_id}"
    assert unblocked_incoming(_decision(armed).state) == 3
    assert _played_ref(MinimumOverblockAgent().act(_decision(armed))) == f"sim:card:{armed_defend.instance_id}"


def test_bridge_intent_damage_is_already_modified() -> None:
    defend = _defend_card()
    strike = CardView(
        ref="sim:card:strike",
        type_id="STRIKE_IRONCLAD",
        cost=1,
        card_type="ATTACK",
        target="ANY_ENEMY",
        base_damage=6,
    )
    decision = _view(
        source="bridge",
        damage=2,
        enemy_powers=(("STRENGTH", 5),),
        hand=(defend, strike),
        legal=(
            LegalAction(PlayCard(card_ref=defend.ref), "", energy_cost=1),
            LegalAction(PlayCard(card_ref=strike.ref, target_ref="sim:enemy:1"), "", energy_cost=1),
            LegalAction(EndTurn(), ""),
        ),
    )
    assert unblocked_incoming(decision.state) == 2
    assert _played_ref(MinimumOverblockAgent().act(decision)) == strike.ref
    assert _played_ref(MinimumUnderblockAgent().act(decision)) == defend.ref


def test_overblock_plays_a_wasteful_defend_when_no_attack_is_legal() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    combat = _combat([defend], enemy_hp=40, intent=attack_intent(2))
    action = MinimumOverblockAgent().act(_decision(combat))
    assert _played_ref(action) == f"sim:card:{defend.instance_id}"


def test_overblock_stops_once_the_incoming_hit_is_covered() -> None:
    first = create_card(CardId.DEFEND_IRONCLAD)
    second = create_card(CardId.DEFEND_IRONCLAD)
    combat = _combat([first, second], enemy_hp=40, intent=attack_intent(2))
    agent = MinimumOverblockAgent()
    action = agent.act(_decision(combat))
    assert isinstance(action, PlayCard)
    assert apply(combat, action)
    assert isinstance(agent.act(_decision(combat)), EndTurn)
    assert combat.hand


def test_overblock_blocks_the_rest_after_the_last_attack() -> None:
    first_defend = create_card(CardId.DEFEND_IRONCLAD)
    second_defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat(
        [first_defend, second_defend, strike],
        enemy_hp=40,
        intent=attack_intent(7),
    )
    agent = MinimumOverblockAgent()
    played: list[str | None] = []
    for _ in range(4):
        action = agent.act(_decision(combat))
        if isinstance(action, EndTurn):
            break
        played.append(_played_ref(action))
        assert apply(combat, action)
    else:
        raise AssertionError("turn did not end")
    defend_refs = {
        f"sim:card:{first_defend.instance_id}",
        f"sim:card:{second_defend.instance_id}",
    }
    strike_ref = f"sim:card:{strike.instance_id}"
    assert len(played) == 3
    assert played[0] in defend_refs
    assert played[1] == strike_ref
    assert played[2] == (defend_refs - {played[0]}).pop()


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


def test_ending_the_fight_beats_block() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, strike], enemy_hp=6, intent=attack_intent(12))
    decision = _decision(combat)
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        action = agent.act(decision)
        assert isinstance(action, PlayCard)
        assert action.card_ref == f"sim:card:{strike.instance_id}"


def test_a_two_card_lethal_beats_block() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    first = create_card(CardId.STRIKE_IRONCLAD)
    second = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, first, second], enemy_hp=12, intent=attack_intent(20))
    decision = _decision(combat)
    strike_refs = {f"sim:card:{first.instance_id}", f"sim:card:{second.instance_id}"}
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        action = agent.act(decision)
        assert isinstance(action, PlayCard)
        assert action.card_ref in strike_refs


def test_block_remains_when_the_turn_cannot_end_the_fight() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    first = create_card(CardId.STRIKE_IRONCLAD)
    second = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, first, second], enemy_hp=13, intent=attack_intent(8))
    decision = _decision(combat)
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert _played_ref(agent.act(decision)) == f"sim:card:{defend.instance_id}"


def test_killing_one_attacker_counts_as_block_while_the_fight_continues() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([defend, strike], enemy_hp=6, intent=attack_intent(11))
    _add_foe(combat, hp=40, intent=attack_intent(1))
    decision = _decision(combat)
    kill = next(
        score
        for score in evaluate_decision(decision)
        if isinstance(score.action, PlayCard) and score.action.target_ref == "sim:enemy:0"
    )
    assert kill.effective_block == 11
    assert kill.total_defensive_value == 11
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        action = agent.act(decision)
        assert isinstance(action, PlayCard)
        assert action.card_ref == f"sim:card:{strike.instance_id}"
        assert action.target_ref == "sim:enemy:0"


def test_attacks_aim_at_the_lowest_hp_enemy() -> None:
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([strike], enemy_hp=30, intent=defend_intent())
    combat.enemies[0].apply_power(PowerId.VULNERABLE, 1)
    _add_foe(combat, hp=8, intent=defend_intent())
    decision = _decision(combat)
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        action = agent.act(decision)
        assert isinstance(action, PlayCard)
        assert action.target_ref == "sim:enemy:1"


def test_a_multi_enemy_lethal_starts_on_the_lowest_hp_enemy() -> None:
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strikes = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(3)]
    combat = _combat([defend, *strikes], enemy_hp=12, intent=attack_intent(15))
    _add_foe(combat, hp=6, intent=attack_intent(15))
    decision = _decision(combat)
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        action = agent.act(decision)
        assert isinstance(action, PlayCard)
        assert action.target_ref == "sim:enemy:1"
        assert action.card_ref != f"sim:card:{defend.instance_id}"


def test_a_lethal_fire_potion_beats_defend() -> None:
    card = _defend_card()
    potion = PotionView(ref="sim:potion:0:FirePotion", slot=0, potion_id="FirePotion", target="ANY_ENEMY")
    decision = _view(
        damage=12,
        enemy_hp=20,
        hand=(card,),
        potions=(potion,),
        legal=(
            LegalAction(PlayCard(card_ref=card.ref), "", energy_cost=1),
            LegalAction(UsePotion(potion_ref=potion.ref, target_ref="sim:enemy:1"), ""),
            LegalAction(EndTurn(), ""),
        ),
    )
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert isinstance(agent.act(decision), UsePotion)


def _score_for(decision: CombatDecision, instance_id: int):
    ref = f"sim:card:{instance_id}"
    return next(
        score
        for score in evaluate_decision(decision)
        if isinstance(score.action, PlayCard) and score.action.card_ref == ref
    )


def test_footwork_is_half_the_extra_block_on_the_deck() -> None:
    footwork = create_card(CardId.FOOTWORK)
    first = create_card(CardId.DEFEND_IRONCLAD)
    second = create_card(CardId.DEFEND_IRONCLAD)
    combat = _combat([footwork], enemy_hp=40, intent=defend_intent())
    combat.draw_pile = [first, second]
    decision = _decision(combat)
    score = _score_for(decision, footwork.instance_id)
    assert score.effective_block == 2
    assert score.total_defensive_value == 2
    assert score.expected_damage == 0
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert _played_ref(agent.act(decision)) == f"sim:card:{footwork.instance_id}"


def test_footwork_does_not_replace_a_defend_that_blocks_more() -> None:
    footwork = create_card(CardId.FOOTWORK)
    defend = create_card(CardId.DEFEND_IRONCLAD)
    combat = _combat([footwork, defend], enemy_hp=40, intent=attack_intent(10))
    decision = _decision(combat)
    assert _score_for(decision, footwork.instance_id).effective_block == 1
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert _played_ref(agent.act(decision)) == f"sim:card:{defend.instance_id}"


def test_inflame_is_half_the_extra_strength_on_attacks() -> None:
    inflame = create_card(CardId.INFLAME)
    first = create_card(CardId.STRIKE_IRONCLAD)
    second = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([inflame, first], enemy_hp=40, intent=defend_intent())
    combat.discard_pile = [second]
    decision = _decision(combat)
    assert _score_for(decision, inflame.instance_id).expected_damage == 2
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert _played_ref(agent.act(decision)) == f"sim:card:{first.instance_id}"


def test_accuracy_is_half_the_extra_shiv_damage() -> None:
    accuracy = create_card(CardId.ACCURACY_CARD)
    blades = create_card(CardId.BLADE_DANCE)
    combat = _combat([accuracy], enemy_hp=40, intent=defend_intent())
    combat.draw_pile = [blades]
    score = _score_for(_decision(combat), accuracy.instance_id)
    assert score.expected_damage == 6


def test_envenom_is_half_a_poison_on_each_attack() -> None:
    envenom = create_card(CardId.ENVENOM_CARD)
    first = create_card(CardId.STRIKE_IRONCLAD)
    second = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([envenom], enemy_hp=40, intent=defend_intent())
    combat.discard_pile = [first, second]
    score = _score_for(_decision(combat), envenom.instance_id)
    assert score.expected_damage == 1


def test_feel_no_pain_is_half_the_block_from_exhausting_cards() -> None:
    power = create_card(CardId.FEEL_NO_PAIN_CARD)
    shiv = create_card(CardId.SHIV)
    combat = _combat([power], enemy_hp=40, intent=defend_intent())
    combat.draw_pile = [shiv]
    score = _score_for(_decision(combat), power.instance_id)
    assert score.effective_block == 1.5


def test_fumes_before_any_damage_uses_the_deck_as_one_round() -> None:
    fumes = create_card(CardId.NOXIOUS_FUMES_CARD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([fumes, strike], enemy_hp=30, intent=defend_intent())
    decision = _decision(combat)
    assert _score_for(decision, fumes.instance_id).expected_damage == 10
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert _played_ref(agent.act(decision)) == f"sim:card:{fumes.instance_id}"


def test_fumes_scales_with_hp_removed_per_round() -> None:
    fumes = create_card(CardId.NOXIOUS_FUMES_CARD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([fumes, strike], enemy_hp=40, intent=defend_intent())
    combat.enemies[0].current_hp = 20
    combat.round_number = 2
    decision = _decision(combat)
    assert _score_for(decision, fumes.instance_id).expected_damage == 4
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        assert _played_ref(agent.act(decision)) == f"sim:card:{strike.instance_id}"


def test_fumes_counts_one_turn_when_nothing_deals_damage() -> None:
    fumes = create_card(CardId.NOXIOUS_FUMES_CARD)
    combat = _combat([fumes], enemy_hp=40, intent=defend_intent())
    assert _score_for(_decision(combat), fumes.instance_id).expected_damage == 2


def test_demon_form_is_strength_times_the_remaining_turns() -> None:
    card = create_card(CardId.DEMON_FORM_CARD)
    first = create_card(CardId.STRIKE_IRONCLAD)
    second = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat([card], enemy_hp=40, intent=defend_intent())
    combat.discard_pile = [first, second]
    combat.enemies[0].current_hp = 30
    combat.round_number = 2
    assert _score_for(_decision(combat), card.instance_id).expected_damage == 18


def test_infinite_blades_is_a_shiv_each_remaining_turn() -> None:
    card = create_card(CardId.INFINITE_BLADES_CARD)
    combat = _combat([card], enemy_hp=40, intent=defend_intent())
    combat.enemies[0].current_hp = 30
    combat.round_number = 2
    assert _score_for(_decision(combat), card.instance_id).expected_damage == 24


@pytest.mark.parametrize("agent_type", [MinimumOverblockAgent, MinimumUnderblockAgent, HeuristicCombatAgent])
@pytest.mark.parametrize(("min_count", "max_count"), [(2, 2), (1, 2)])
def test_a_one_toggle_menu_finishes_instead_of_toggling_one_card(agent_type, min_count, max_count) -> None:
    cards = [create_card(CardId.ASCENDERS_BANE)] + [create_card(CardId.STRIKE_IRONCLAD) for _ in range(3)]
    combat = _combat(list(cards), enemy_hp=30, intent=attack_intent(6))
    resolved: list[list] = []
    combat.request_multi_card_choice(
        prompt="Choose hand cards to discard",
        cards=cards,
        source_pile="hand",
        resolver=lambda selected: resolved.append(list(selected)),
        min_count=min_count,
        max_count=max_count,
    )
    agent = agent_type()
    for _ in range(10):
        if combat.pending_choice is None:
            break
        assert apply(combat, agent.act(_decision(combat)))
    assert combat.pending_choice is None
    assert len(resolved) == 1
    assert min_count <= len(resolved[0]) <= max_count


def test_play_combat_accepts_either_agent_for_a_lethal_strike() -> None:
    for agent in (MinimumOverblockAgent(), MinimumUnderblockAgent()):
        strike = create_card(CardId.STRIKE_IRONCLAD)
        combat = _combat([strike], enemy_hp=1, intent=attack_intent(6))
        records = play_combat(combat, agent, episode_id="heuristic-kill")
        assert combat.is_over
        assert records
        assert isinstance(records[0].chosen, PlayCard)
        assert records[0].chosen.card_ref == f"sim:card:{strike.instance_id}"
