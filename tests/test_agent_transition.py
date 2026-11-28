"""Pins for combat transition types, clone_combat, and seeded simulate. Stages 0 through 4."""

from __future__ import annotations

from dataclasses import fields

import pytest

import sts2_env.cards.colorless  # noqa: F401  (loads the colorless effect registry)
import sts2_env.cards.silent  # noqa: F401  (loads the Silent effect registry)
import sts2_env.potions.all  # noqa: F401  (registers potion models)
import sts2_env.powers  # noqa: F401  (registers power classes)
from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    SkipSelection,
    UsePotion,
)
from sts2_env.cards.colorless import SPLASH_CHOICE_PROMPT
from sts2_env.agents.adapters.simulator import apply, decision_from_combat
from sts2_env.agents.adapters.transition import (
    RngCursor,
    TransitionMeta,
    TransitionOutcome,
    TransitionResult,
    clone_combat,
    open_state,
    rng_cursors,
    simulate,
)
from sts2_env.core.damage import apply_damage, calculate_damage
from sts2_env.core.enums import CardId, CombatSide, PowerId, ValueProp
from sts2_env.potions.base import create_potion
import sts2_env.cards.base as card_base
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.rng import Rng
from sts2_env.core.selection import PendingCardChoice
from sts2_env.monsters.intents import attack_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState
from sts2_env.orbs.base import OrbQueue
from sts2_env.relics.base import RelicId
from sts2_env.relics.registry import create_relic_by_name
from sts2_env.run.run_state import PlayerState, RunRngSet


def _bare() -> CombatState:
    return CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[],
        rng_seed=1,
        character_id="Ironclad",
    )


class _RunStreams:
    def __init__(self, rng: RunRngSet) -> None:
        self.rng = rng


def _add_enemy(combat: CombatState, *, hp: int = 40) -> Creature:
    move = MoveState("HIT", lambda _combat: None, [attack_intent(6)])
    ai = MonsterAI({move.state_id: move}, move.state_id, Rng(1))
    enemy = Creature(max_hp=hp, current_hp=hp, side=CombatSide.ENEMY, monster_id="JAW_WORM")
    combat.add_enemy(enemy, ai)
    return enemy


def test_open_state_borrows_a_clean_fight() -> None:
    combat = _bare()
    state = open_state(combat, episode_id="ep-1", player_id=0)
    assert state.combat is combat
    assert state.episode_id == "ep-1"
    assert state.player_id == 0
    assert state._replay is None
    assert state._mint_before is None
    assert "ancestor" not in vars(state)
    assert "suffix" not in vars(state)
    view = state.view()
    assert view.source == "simulator"
    assert view.episode_id == "ep-1"


@pytest.mark.parametrize(
    "field",
    ["pending_choice", "_pending_play", "_pending_draw", "_pending_turn_setup"],
)
def test_open_state_refuses_a_paused_fight(field: str) -> None:
    combat = _bare()
    if field == "pending_choice":
        combat.pending_choice = PendingCardChoice("pick", [], lambda _selected: None)
    elif field == "_pending_turn_setup":
        combat._pending_turn_setup = lambda: None
    else:
        setattr(combat, field, {})
    with pytest.raises(ValueError, match="clean player wait"):
        open_state(combat)


def test_transition_result_fields_match_the_contract() -> None:
    assert {item.name for item in fields(RngCursor)} == {"name", "seed", "counter"}
    assert {item.name for item in fields(TransitionMeta)} == {
        "deterministic",
        "opened_choice",
        "combat_over",
        "player_won",
        "rng_before",
        "rng_after",
        "prompt",
    }
    assert {item.name for item in fields(TransitionOutcome)} == {"probability", "state", "halt"}
    assert {item.name for item in fields(TransitionResult)} == {
        "action",
        "status",
        "outcomes",
        "rejection",
        "meta",
    }
    assert RngCursor.__dataclass_params__.frozen
    assert TransitionMeta.__dataclass_params__.frozen
    assert TransitionResult.__dataclass_params__.frozen
    assert not TransitionOutcome.__dataclass_params__.frozen
    assert hasattr(RngCursor, "__slots__")
    assert hasattr(TransitionMeta, "__slots__")
    assert hasattr(TransitionResult, "__slots__")
    assert not hasattr(TransitionOutcome, "__slots__")

    action = EndTurn()
    result = TransitionResult(
        action=action,
        status="rejected",
        outcomes=(),
        rejection="not a legal action",
        meta=TransitionMeta(
            deterministic=True,
            opened_choice=False,
            combat_over=False,
            player_won=None,
            rng_before=(),
            rng_after=(),
        ),
    )
    assert result.action == action
    assert not hasattr(result, "ancestor")
    assert not hasattr(result, "suffix")
    assert isinstance(result.meta, TransitionMeta)


def test_clone_play_shuffle_and_draw_leaves_the_source_unchanged() -> None:
    strike = create_card(CardId.STRIKE_SILENT)
    first = create_card(CardId.DEFEND_SILENT)
    second = create_card(CardId.DEFEND_SILENT)
    combat = _bare()
    combat.hand = [strike]
    combat.discard_pile = [first, second]
    combat.draw_pile = []
    combat.energy = 3
    strike.owner = combat.player
    enemy = _add_enemy(combat)
    combat._played_cards_this_turn.append(strike)
    combat._energy_spent_this_turn[combat.player] = 4
    played_len = len(combat._played_cards_this_turn)
    hand_len = len(combat.hand)
    draw_len = len(combat.draw_pile)
    discard_len = len(combat.discard_pile)
    exhaust_len = len(combat.exhaust_pile)
    play_len = len(combat.play_pile)
    player_hp = combat.player.current_hp
    enemy_hp = enemy.current_hp
    energy = combat.energy
    cursors = rng_cursors(combat)

    clone = clone_combat(combat)
    assert clone.play_card(0, 0)
    clone.draw_cards(clone.player, 1)

    assert len(combat.hand) == hand_len
    assert combat.hand[0] is strike
    assert len(combat.draw_pile) == draw_len
    assert len(combat.discard_pile) == discard_len
    assert len(combat.exhaust_pile) == exhaust_len
    assert len(combat.play_pile) == play_len
    assert combat.player.current_hp == player_hp
    assert enemy.current_hp == enemy_hp
    assert combat.energy == energy
    assert len(combat._played_cards_this_turn) == played_len
    assert combat._played_cards_this_turn[0] is strike
    assert combat._energy_spent_this_turn[combat.player] == 4
    assert rng_cursors(combat) == cursors
    assert clone.player.current_hp == player_hp
    assert clone.enemies[0].current_hp < enemy_hp
    assert clone.energy < energy
    assert len(clone._played_cards_this_turn) == played_len + 1
    assert clone._played_cards_this_turn[0] is not strike
    assert clone._played_cards_this_turn[0].instance_id == strike.instance_id
    assert clone._energy_spent_this_turn[clone.player] == 5
    assert combat.player not in clone._energy_spent_this_turn
    assert rng_cursors(clone) != cursors


def test_clone_keeps_card_instance_ids() -> None:
    strike_a = create_card(CardId.STRIKE_IRONCLAD)
    strike_b = create_card(CardId.STRIKE_IRONCLAD)
    combat = _bare()
    combat.hand = [strike_a, strike_b]
    strike_a.owner = combat.player
    strike_b.owner = combat.player
    strike_a.energy_spent = 2
    before = card_base._next_instance_id

    clone = clone_combat(combat)

    assert card_base._next_instance_id == before
    assert strike_a.instance_id != strike_b.instance_id
    assert [card.instance_id for card in clone.hand] == [strike_a.instance_id, strike_b.instance_id]
    assert [card.card_id for card in clone.hand] == [CardId.STRIKE_IRONCLAD, CardId.STRIKE_IRONCLAD]
    assert clone.hand[0] is not strike_a
    assert clone.hand[1] is not strike_b
    assert clone.hand is not combat.hand
    assert clone.hand[0].owner is clone.player
    assert clone.hand[1].owner is clone.player
    assert clone.hand[0].energy_spent == 2
    assert not hasattr(clone.hand[1], "energy_spent")
    assert clone._primary_player_state.zone_map is not combat._primary_player_state.zone_map
    assert clone._primary_player_state.zone_map["hand"] is clone.hand
    assert clone._primary_player_state.player_state is not combat._primary_player_state.player_state
    assert clone._primary_player_state.player_state.player_id == combat.player_id


def test_clone_copies_vulnerable_as_a_new_power() -> None:
    combat = _bare()
    enemy = _add_enemy(combat)
    enemy.apply_power(PowerId.VULNERABLE, 2, applier=combat.player)
    enemy.powers[PowerId.VULNERABLE].skip_next_tick = True

    clone = clone_combat(combat)
    copied = clone.enemies[0].powers[PowerId.VULNERABLE]

    assert copied is not enemy.powers[PowerId.VULNERABLE]
    assert copied.amount == 2
    assert copied.skip_next_tick is True
    assert copied.applier is clone.player
    assert copied.applier is not combat.player


def test_clone_copies_relic_instance() -> None:
    combat = _bare()
    relic = create_relic_by_name(RelicId.IRON_CLUB)
    relic._cards_played = 3
    combat.relics = [relic]

    clone = clone_combat(combat)

    assert clone.relics[0] is not relic
    assert clone.relics[0].relic_id == relic.relic_id
    assert clone.relics[0]._cards_played == 3
    assert relic._cards_played == 3


def test_clone_orb_queue_is_a_new_object() -> None:
    combat = _bare()
    combat.orb_queue = OrbQueue(4)

    clone = clone_combat(combat)

    assert clone.orb_queue is not combat.orb_queue
    assert clone.orb_queue.capacity == 4
    assert clone.orb_queue.orbs == []


def test_clone_run_shuffle_does_not_advance_the_source() -> None:
    combat = _bare()
    combat.discard_pile = [create_card(CardId.DEFEND_SILENT), create_card(CardId.DEFEND_SILENT)]
    combat.draw_pile = []
    holder = _RunStreams(RunRngSet(123))
    combat._primary_player_state.player_state.run_state = holder
    source_shuffle = holder.rng.shuffle
    before = source_shuffle.counter

    clone = clone_combat(combat)
    clone_set = clone._primary_player_state.player_state.run_state.rng
    clone_shuffle = clone_set.shuffle

    assert clone_shuffle is not source_shuffle
    assert clone_shuffle.seed == source_shuffle.seed
    assert clone_shuffle.counter == before
    assert clone_set.combat_potion is clone_set.combat_potion_generation
    assert clone_set.combat_potion is not holder.rng.combat_potion
    names = [cursor.name for cursor in rng_cursors(combat)]
    assert names == sorted(names)
    assert "combat" in names
    assert "shuffle" in names
    assert "niche" not in names
    assert "rewards" not in names

    clone.draw_cards(clone.player, 1)

    assert source_shuffle.counter == before
    assert clone_shuffle.counter > before


def test_rng_cursors_without_a_run_state() -> None:
    combat = _bare()
    combat.rng.next_int(0, 1)
    assert rng_cursors(combat) == (RngCursor("combat", combat.rng.seed, combat.rng.counter),)


@pytest.mark.parametrize(
    "field",
    ["pending_choice", "_pending_play", "_pending_draw", "_pending_turn_setup"],
)
def test_clone_combat_refuses_a_paused_fight(field: str) -> None:
    combat = _bare()
    if field == "pending_choice":
        combat.pending_choice = PendingCardChoice("pick", [], lambda _selected: None)
    elif field == "_pending_turn_setup":
        combat._pending_turn_setup = lambda: None
    else:
        setattr(combat, field, {})
    with pytest.raises(ValueError, match="clean player wait"):
        clone_combat(combat)


def test_clone_creatures_point_at_the_clone() -> None:
    combat = _bare()
    enemy = _add_enemy(combat)
    ally = PlayerState(player_id=2, character_id="Silent", max_hp=50, current_hp=40, gold=5, deck=[])
    combat.add_ally_player(ally)
    player_state = combat._primary_player_state.player_state
    combat._energy_spent_this_turn[combat.player] = 4
    combat._card_play_round_counts[(combat.round_number, combat.player)] = 2
    assert player_state.combat_state is combat
    assert ally.combat_state is combat

    clone = clone_combat(combat)

    assert player_state.combat_state is combat
    assert ally.combat_state is combat
    assert clone._primary_player_state.player_state is not player_state
    assert clone._primary_player_state.player_state.combat_state is clone
    assert clone._ally_player_states[0].player_state is not ally
    assert clone._ally_player_states[0].player_state.player_id == 2
    assert clone._ally_player_states[0].player_state.combat_state is clone
    for creature in [clone.player, *clone.allies, *clone.enemies]:
        assert creature.combat_state is clone
        assert creature is not combat.player
        assert creature is not enemy
    assert set(clone._energy_spent_this_turn) == {clone.player}
    assert combat.player not in clone._energy_spent_this_turn
    assert clone._energy_spent_this_turn[clone.player] == 4
    assert clone._card_play_round_counts[(clone.round_number, clone.player)] == 2
    assert (combat.round_number, combat.player) not in clone._card_play_round_counts


_EPISODE = "ep-sim"
_PLAYER = 1
_BITE = 7


def _bite(combat: CombatState) -> None:
    """Deal a fixed hit to the player of the fight this move is given."""

    apply_damage(combat.player, _BITE, ValueProp.MOVE, combat, combat.enemies[0])


def _neutralize_fight(*, enemy_hp: int, vulnerable: bool) -> tuple[CombatState, PlayCard]:
    card = create_card(CardId.NEUTRALIZE)
    combat = _bare()
    combat.hand = [card]
    combat.energy = 3
    card.owner = combat.player
    enemy = _add_enemy(combat, hp=enemy_hp)
    if vulnerable:
        enemy.apply_power(PowerId.VULNERABLE, 2, applier=combat.player)
    action = PlayCard(
        card_ref=f"sim:card:{card.instance_id}",
        target_ref=f"sim:enemy:{enemy.combat_id}",
    )
    return combat, action


def _block_potion_fight() -> tuple[CombatState, UsePotion]:
    combat = _bare()
    combat.energy = 3
    combat.potions = [create_potion("BlockPotion", slot=0)]
    _add_enemy(combat, hp=40)
    return combat, UsePotion(potion_ref="sim:potion:0:BlockPotion")


def _end_turn_fight() -> tuple[CombatState, EndTurn]:
    draw = [create_card(CardId.DEFEND_SILENT) for _ in range(5)]
    combat = _bare()
    combat.hand = []
    combat.draw_pile = list(draw)
    combat.discard_pile = []
    combat.energy = 3
    move = MoveState("HIT", _bite, [attack_intent(_BITE)], follow_up_id="HIT")
    ai = MonsterAI({move.state_id: move}, move.state_id, Rng(1))
    enemy = Creature(max_hp=40, current_hp=40, side=CombatSide.ENEMY, monster_id="JAW_WORM")
    combat.add_enemy(enemy, ai)
    return combat, EndTurn()


def _simulate_matches_twin(build):
    card_base.reset_instance_counter()
    combat, action = build()
    card_base.reset_instance_counter()
    twin, twin_action = build()
    assert twin_action == action
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    before = rng_cursors(combat)
    hand = combat.hand
    cards = tuple(combat.hand)
    player_hp = combat.player.current_hp
    enemy_hp = tuple(enemy.current_hp for enemy in combat.enemies)
    round_number = combat.round_number
    result = simulate(state, action)
    assert result.status == "applied"
    assert result.action == action
    assert result.rejection is None
    assert result.meta.deterministic is True
    assert result.meta.rng_before == before
    assert len(result.outcomes) == 1
    outcome = result.outcomes[0]
    assert outcome.probability == 1.0
    assert outcome.state._replay is None
    assert apply(twin, action, player_id=_PLAYER) is True
    assert outcome.state.view() == decision_from_combat(
        twin,
        episode_id=_EPISODE,
        player_id=_PLAYER,
    ).state
    assert outcome.state.combat is not combat
    assert state.combat is combat
    assert combat.hand is hand
    assert tuple(combat.hand) == cards
    assert combat.player.current_hp == player_hp
    assert tuple(enemy.current_hp for enemy in combat.enemies) == enemy_hp
    assert combat.round_number == round_number
    assert rng_cursors(combat) == before
    again = simulate(state, action)
    assert again.status == "applied"
    assert again.outcomes[0].halt == outcome.halt
    assert again.outcomes[0].state.view() == outcome.state.view()
    assert again.meta.rng_before == result.meta.rng_before
    assert again.meta.rng_after == result.meta.rng_after
    assert rng_cursors(again.outcomes[0].state.combat) == rng_cursors(outcome.state.combat)
    assert again.outcomes[0].state.combat is not outcome.state.combat
    assert result.meta.rng_after == rng_cursors(outcome.state.combat)
    assert state.combat is combat
    assert combat.hand is hand
    assert combat.player.current_hp == player_hp
    assert combat.round_number == round_number
    assert rng_cursors(combat) == before
    return combat, twin, action, result


def test_simulate_neutralize_uses_vulnerable_damage() -> None:
    combat, _twin, _action, result = _simulate_matches_twin(
        lambda: _neutralize_fight(enemy_hp=40, vulnerable=True)
    )
    outcome = result.outcomes[0]
    card = combat.hand[0]
    probe = clone_combat(combat)
    expected = calculate_damage(
        card.base_damage,
        probe.player,
        probe.enemies[0],
        ValueProp.MOVE,
        probe,
    )
    assert expected != card.base_damage
    assert outcome.state.combat.enemies[0].current_hp == 40 - expected
    assert outcome.halt == "awaiting_action"
    assert result.meta.opened_choice is False
    assert result.meta.combat_over is False
    assert result.meta.player_won is None
    assert result.meta.prompt is None
    cloned = clone_combat(outcome.state.combat)
    assert decision_from_combat(
        cloned,
        episode_id=_EPISODE,
        player_id=_PLAYER,
    ).state == outcome.state.view()


def test_simulate_neutralize_that_kills_rejects_a_later_play() -> None:
    _combat, _twin, action, result = _simulate_matches_twin(
        lambda: _neutralize_fight(enemy_hp=1, vulnerable=False)
    )
    outcome = result.outcomes[0]
    assert outcome.halt == "combat_over"
    assert result.meta.combat_over is True
    assert result.meta.player_won is True
    assert outcome.state.combat.is_over is True
    assert outcome.state.combat.player_won is True
    rejected = simulate(outcome.state, action)
    assert rejected.status == "rejected"
    assert rejected.outcomes == ()
    assert rejected.rejection == "not a legal action"
    assert rejected.action == action
    assert rejected.meta.rng_before == rejected.meta.rng_after
    assert rejected.meta.opened_choice is False
    assert rejected.meta.combat_over is False
    assert rejected.meta.player_won is None
    assert rejected.meta.prompt is None
    assert outcome.state.combat.is_over is True
    assert outcome.state.combat.player_won is True


def test_simulate_block_potion_empties_the_fork_slot() -> None:
    combat, _twin, _action, result = _simulate_matches_twin(_block_potion_fight)
    outcome = result.outcomes[0]
    assert outcome.halt == "awaiting_action"
    assert outcome.state.view().potions == ()
    assert outcome.state.combat.player.block == 12
    assert combat.potions[0] is not None
    assert combat.potions[0].potion_id == "BlockPotion"
    assert result.meta.rng_before == result.meta.rng_after


def test_simulate_end_turn_hits_and_draws_on_the_fork() -> None:
    combat, twin, _action, result = _simulate_matches_twin(_end_turn_fight)
    outcome = result.outcomes[0]
    drawn = [f"sim:card:{card.instance_id}" for card in combat.draw_pile]
    assert outcome.halt == "awaiting_action"
    assert outcome.state.combat.player.current_hp == combat.player.current_hp - _BITE
    assert twin.player.current_hp == outcome.state.combat.player.current_hp
    assert [card.ref for card in outcome.state.view().hand] == drawn
    assert combat.round_number == 1
    assert combat.hand == []
    assert combat.discard_pile == []
    assert outcome.state.view().round_number == 2


def test_simulate_rejects_a_missing_row_without_forking(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("forked")

    monkeypatch.setattr("sts2_env.agents.adapters.transition.clone_combat", _forbidden)
    monkeypatch.setattr("sts2_env.agents.adapters.transition.apply", _forbidden)
    card_base.reset_instance_counter()
    combat, _action = _neutralize_fight(enemy_hp=40, vulnerable=False)
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    before = rng_cursors(combat)
    action = PlayCard(card_ref="bridge:card:1", target_ref="sim:enemy:0")
    result = simulate(state, action)
    assert result.status == "rejected"
    assert result.outcomes == ()
    assert result.rejection == "not a legal action"
    assert result.action == action
    assert result.meta.deterministic is True
    assert result.meta.rng_before == before
    assert result.meta.rng_after == before
    assert result.meta.opened_choice is False
    assert result.meta.combat_over is False
    assert result.meta.player_won is None
    assert result.meta.prompt is None
    assert state.combat is combat
    assert rng_cursors(combat) == before
    assert combat.player.current_hp == 70
    assert combat.enemies[0].current_hp == 40


def _skill_fight(
    card,
    others: list,
    draw: list | None = None,
) -> tuple[CombatState, PlayCard]:
    combat = _bare()
    combat.hand = [card, *others]
    combat.draw_pile = list(draw or [])
    combat.discard_pile = []
    combat.energy = 3
    _add_enemy(combat)
    return combat, PlayCard(card_ref=f"sim:card:{card.instance_id}")


def _ids(cards) -> tuple[int, ...]:
    return tuple(card.instance_id for card in cards)


def test_simulate_survivor_menu_replays_a_select_on_a_new_fork() -> None:
    survivor = create_card(CardId.SURVIVOR)
    first = create_card(CardId.STRIKE_SILENT)
    second = create_card(CardId.DEFEND_SILENT)
    combat, action = _skill_fight(survivor, [first, second])
    hand = combat.hand
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    before = rng_cursors(combat)

    result = simulate(state, action)
    choice = result.outcomes[0].state
    assert result.status == "applied"
    assert result.outcomes[0].halt == "awaiting_choice"
    assert result.meta.opened_choice is True
    assert result.meta.prompt == "Choose a hand card to discard"
    assert choice.view().choice is not None
    assert [card.ref for card in choice.view().choice.cards] == [
        f"sim:card:{first.instance_id}",
        f"sim:card:{second.instance_id}",
    ]
    assert choice.combat.player.block == 8
    assert _ids(choice.combat.play_pile) == (survivor.instance_id,)
    assert choice.combat._pending_play is not None
    assert choice._replay is not None
    assert choice._replay[0] is state
    assert choice._replay[1] == (result.action,)
    assert choice.combat is not combat
    assert combat.hand is hand
    assert _ids(combat.hand) == (survivor.instance_id, first.instance_id, second.instance_id)
    assert combat.player.block == 0
    assert rng_cursors(combat) == before
    with pytest.raises(ValueError, match="clean player wait"):
        clone_combat(choice.combat)

    choice_cursors = rng_cursors(choice.combat)
    rejected = simulate(choice, PlayCard(card_ref=f"sim:card:{first.instance_id}"))
    assert rejected.status == "rejected"
    assert rejected.outcomes == ()
    assert rejected.rejection == "not a legal action"
    assert rng_cursors(choice.combat) == choice_cursors
    assert choice._replay[1] == (result.action,)

    select = SelectCards(card_refs=(f"sim:card:{first.instance_id}",))
    cursors = rng_cursors(choice.combat)
    hand_ids = _ids(choice.combat.hand)
    resolved = simulate(choice, select)
    again = simulate(choice, select)
    assert resolved.status == "applied"
    assert resolved.outcomes[0].halt == "awaiting_action"
    assert resolved.outcomes[0].state._replay is None
    assert resolved.outcomes[0].state._mint_before is None
    assert first.instance_id in _ids(resolved.outcomes[0].state.combat.discard_pile)
    assert again.outcomes[0].halt == resolved.outcomes[0].halt
    assert again.outcomes[0].state.view() == resolved.outcomes[0].state.view()
    assert again.meta.rng_before == resolved.meta.rng_before
    assert again.meta.rng_after == resolved.meta.rng_after
    assert rng_cursors(again.outcomes[0].state.combat) == rng_cursors(resolved.outcomes[0].state.combat)
    assert again.outcomes[0].state.combat is not resolved.outcomes[0].state.combat
    assert _ids(choice.combat.hand) == hand_ids
    assert rng_cursors(choice.combat) == cursors
    assert choice._replay[1] == (result.action,)
    first_discard = _ids(resolved.outcomes[0].state.combat.discard_pile)
    first_hand = _ids(resolved.outcomes[0].state.combat.hand)
    first_block = resolved.outcomes[0].state.combat.player.block

    other = simulate(choice, SelectCards(card_refs=(f"sim:card:{second.instance_id}",)))
    assert other.outcomes[0].state.combat is not resolved.outcomes[0].state.combat
    assert second.instance_id in _ids(other.outcomes[0].state.combat.discard_pile)
    assert _ids(resolved.outcomes[0].state.combat.discard_pile) == first_discard
    assert _ids(resolved.outcomes[0].state.combat.hand) == first_hand
    assert resolved.outcomes[0].state.combat.player.block == first_block
    assert _ids(choice.combat.hand) == hand_ids
    assert choice._replay[1] == (result.action,)
    assert combat.hand is hand
    assert combat.player.block == 0
    cloned = clone_combat(resolved.outcomes[0].state.combat)
    assert decision_from_combat(
        cloned,
        episode_id=_EPISODE,
        player_id=_PLAYER,
    ).state == resolved.outcomes[0].state.view()


def test_simulate_survivor_one_card_resolves_inside_the_play() -> None:
    survivor = create_card(CardId.SURVIVOR)
    other = create_card(CardId.DEFEND_SILENT)
    combat, action = _skill_fight(survivor, [other])
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    hand = combat.hand

    result = simulate(state, action)
    outcome = result.outcomes[0]
    assert outcome.halt == "awaiting_action"
    assert result.meta.opened_choice is False
    assert result.meta.prompt is None
    assert outcome.state._replay is None
    assert outcome.state._mint_before is None
    assert other.instance_id in _ids(outcome.state.combat.discard_pile)
    assert outcome.state.view().choice is None
    assert combat.hand is hand
    assert _ids(combat.hand) == (survivor.instance_id, other.instance_id)
    assert combat.discard_pile == []
    clone_combat(outcome.state.combat)


def test_simulate_acrobatics_discards_on_the_fork_only() -> None:
    acrobatics = create_card(CardId.ACROBATICS)
    drawn = [
        create_card(CardId.STRIKE_SILENT),
        create_card(CardId.DEFEND_SILENT),
        create_card(CardId.NEUTRALIZE),
    ]
    combat, action = _skill_fight(acrobatics, [], drawn)
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    draw_len = len(combat.draw_pile)
    draw_refs = [f"sim:card:{card.instance_id}" for card in drawn]

    result = simulate(state, action)
    choice = result.outcomes[0].state
    assert result.outcomes[0].halt == "awaiting_choice"
    assert [card.ref for card in choice.view().hand] == draw_refs
    assert choice.view().choice is not None
    assert [card.ref for card in choice.view().choice.cards] == draw_refs
    assert len(combat.draw_pile) == draw_len
    assert _ids(combat.hand) == (acrobatics.instance_id,)

    resolved = simulate(choice, SelectCards(card_refs=(draw_refs[0],)))
    assert drawn[0].instance_id in _ids(resolved.outcomes[0].state.combat.discard_pile)
    assert len(combat.draw_pile) == draw_len
    assert _ids(combat.draw_pile) == _ids(drawn)
    assert _ids(combat.hand) == (acrobatics.instance_id,)
    assert combat.discard_pile == []
    assert _ids(choice.combat.hand) == _ids(drawn)


def test_simulate_splash_offers_cards_and_keeps_the_source_hand() -> None:
    splash = create_card(CardId.SPLASH)
    combat, action = _skill_fight(splash, [])
    streams = RunRngSet(7)
    combat._primary_player_state.player_state.run_state = _RunStreams(streams)
    generation = streams.combat_card_generation
    before_counter = generation.counter
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)

    result = simulate(state, action)
    choice = result.outcomes[0].state
    assert result.outcomes[0].halt == "awaiting_choice"
    assert result.meta.prompt == SPLASH_CHOICE_PROMPT
    assert choice.view().choice is not None
    offered = [card.ref for card in choice.view().choice.cards]
    assert offered
    moved = next(cursor for cursor in result.meta.rng_after if cursor.name == "combat_card_generation")
    assert moved.counter > before_counter
    assert generation.counter == before_counter
    assert _ids(combat.hand) == (splash.instance_id,)

    resolved = simulate(choice, SelectCards(card_refs=(offered[0],)))
    assert any(card.ref == offered[0] for card in resolved.outcomes[0].state.view().hand)
    assert all(f"sim:card:{card.instance_id}" != offered[0] for card in combat.hand)
    assert _ids(combat.hand) == (splash.instance_id,)
    assert generation.counter == before_counter
    assert all(f"sim:card:{card.instance_id}" != offered[0] for card in choice.combat.hand)


_RUN_STREAMS = (
    "shuffle",
    "combat_targets",
    "combat_card_selection",
    "combat_card_generation",
    "combat_energy_costs",
    "combat_potion_generation",
    "combat_orbs",
    "monster_ai",
)


def _attach_run(combat: CombatState, seed: int = 11) -> RunRngSet:
    streams = RunRngSet(seed)
    combat._primary_player_state.player_state.run_state = _RunStreams(streams)
    return streams


def _run_rng(combat: CombatState) -> RunRngSet | None:
    player_state = getattr(getattr(combat, "_primary_player_state", None), "player_state", None)
    run_state = getattr(player_state, "run_state", None)
    rng_set = getattr(run_state, "rng", None)
    if isinstance(rng_set, RunRngSet):
        return rng_set
    return None


def _advance_streams(combat: CombatState) -> None:
    """Draw once on each reported stream so a reset counter cannot pass."""

    combat.rng.next_int(0, 3)
    rng_set = _run_rng(combat)
    if rng_set is None:
        return
    for name in _RUN_STREAMS:
        getattr(rng_set, name).next_int(0, 3)


def _counter_snapshot(combat: CombatState) -> tuple[tuple[str, Rng, int], ...]:
    rows: list[tuple[str, Rng, int]] = [("combat", combat.rng, combat.rng.counter)]
    rng_set = _run_rng(combat)
    if rng_set is not None:
        for name in _RUN_STREAMS:
            stream = getattr(rng_set, name)
            rows.append((name, stream, stream.counter))
    return tuple(rows)


def _assert_counters_same(
    combat: CombatState,
    snapshot: tuple[tuple[str, Rng, int], ...],
) -> None:
    again = _counter_snapshot(combat)
    assert len(again) == len(snapshot)
    for (name, stream, counter), (name_again, stream_again, counter_again) in zip(snapshot, again):
        assert name_again == name
        assert stream_again is stream
        assert counter_again == counter


def _cursor_triples(cursors: tuple[RngCursor, ...]) -> list[tuple[str, int, int]]:
    return [(cursor.name, cursor.seed, cursor.counter) for cursor in cursors]


def _assert_rejected(
    result: TransitionResult,
    action: CombatAction,
    before: tuple[RngCursor, ...],
) -> None:
    assert result.status == "rejected"
    assert result.outcomes == ()
    assert result.rejection == "not a legal action"
    assert result.action == action
    assert result.meta.deterministic is True
    assert result.meta.rng_before == before
    assert result.meta.rng_after == before
    assert result.meta.opened_choice is False
    assert result.meta.combat_over is False
    assert result.meta.player_won is None
    assert result.meta.prompt is None


def test_simulate_rejects_illegal_actions_without_moving_cursors() -> None:
    curse = create_card(CardId.ASCENDERS_BANE)
    assert curse.is_unplayable
    curse_fight = _bare()
    curse_fight.hand = [curse]
    curse_fight.energy = 3
    _add_enemy(curse_fight)
    _attach_run(curse_fight, seed=3)
    _advance_streams(curse_fight)
    curse_state = open_state(curse_fight, episode_id=_EPISODE, player_id=_PLAYER)
    curse_action = PlayCard(card_ref=f"sim:card:{curse.instance_id}")

    bridge_fight, _legal = _neutralize_fight(enemy_hp=40, vulnerable=False)
    _attach_run(bridge_fight, seed=5)
    _advance_streams(bridge_fight)
    bridge_state = open_state(bridge_fight, episode_id=_EPISODE, player_id=_PLAYER)
    bridge_action = PlayCard(card_ref="bridge:card:1", target_ref="sim:enemy:0")

    survivor = create_card(CardId.SURVIVOR)
    menu_fight, play = _skill_fight(
        survivor,
        [create_card(CardId.STRIKE_SILENT), create_card(CardId.DEFEND_SILENT)],
    )
    _attach_run(menu_fight, seed=9)
    _advance_streams(menu_fight)
    menu_state = open_state(menu_fight, episode_id=_EPISODE, player_id=_PLAYER)
    opened = simulate(menu_state, play)
    assert opened.status == "applied"
    assert opened.outcomes[0].halt == "awaiting_choice"
    choice = opened.outcomes[0].state
    menu_action = EndTurn()

    cases = (
        (curse_state, curse_action),
        (bridge_state, bridge_action),
        (choice, menu_action),
    )
    for state, action in cases:
        snapshot = _counter_snapshot(state.combat)
        before = rng_cursors(state.combat)
        result = simulate(state, action)
        _assert_rejected(result, action, before)
        _assert_counters_same(state.combat, snapshot)
        assert rng_cursors(state.combat) == before


def test_actions_that_draw_nothing_leave_cursors_equal() -> None:
    builds = (
        lambda: _neutralize_fight(enemy_hp=40, vulnerable=False),
        _block_potion_fight,
    )
    for build in builds:
        combat, action = build()
        assert combat.draw_pile == []
        assert combat.discard_pile == []
        state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
        snapshot = _counter_snapshot(combat)
        before = rng_cursors(combat)
        result = simulate(state, action)
        assert result.status == "applied"
        assert result.outcomes[0].halt == "awaiting_action"
        assert result.meta.rng_before == before
        assert result.meta.rng_after == before
        assert _cursor_triples(result.meta.rng_after) == [("combat", combat.rng.seed, combat.rng.counter)]
        _assert_counters_same(combat, snapshot)
        fork = result.outcomes[0].state.combat
        assert fork.rng is not combat.rng
        assert rng_cursors(fork) == before


def test_simulate_splash_moves_combat_card_generation_only() -> None:
    splash = create_card(CardId.SPLASH)
    combat, action = _skill_fight(splash, [])
    streams = _attach_run(combat, seed=7)
    generation = streams.combat_card_generation
    before_counter = generation.counter
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    snapshot = _counter_snapshot(combat)
    before = rng_cursors(combat)

    result = simulate(state, action)
    assert result.status == "applied"
    assert result.meta.rng_before == before
    after = {cursor.name: cursor for cursor in result.meta.rng_after}
    before_by_name = {cursor.name: cursor for cursor in before}
    moved = after["combat_card_generation"]
    assert moved.counter > before_by_name["combat_card_generation"].counter
    assert moved.seed == before_by_name["combat_card_generation"].seed
    for name, cursor in before_by_name.items():
        if name == "combat_card_generation":
            continue
        assert after[name] == cursor
    assert generation.counter == before_counter
    _assert_counters_same(combat, snapshot)
    successor = result.outcomes[0].state.combat
    successor_generation = successor._primary_player_state.player_state.run_state.rng.combat_card_generation
    assert successor_generation is not generation
    assert successor_generation.counter == moved.counter


def test_two_applied_calls_sort_cursor_names_the_same_way() -> None:
    combat, action = _neutralize_fight(enemy_hp=40, vulnerable=False)
    _attach_run(combat, seed=19)
    _advance_streams(combat)
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    first = simulate(state, action)
    second = simulate(state, action)
    assert first.status == "applied"
    assert second.status == "applied"
    assert _cursor_triples(first.meta.rng_before) == _cursor_triples(second.meta.rng_before)
    assert _cursor_triples(first.meta.rng_after) == _cursor_triples(second.meta.rng_after)
    names = [cursor.name for cursor in first.meta.rng_after]
    assert names == sorted(names)
    assert names == [cursor.name for cursor in second.meta.rng_after]
    assert "combat" in names
    assert "combat_card_generation" in names
    assert "shuffle" in names
    assert first.outcomes[0].state.combat is not second.outcomes[0].state.combat


def test_finished_fight_rejects_every_combat_action() -> None:
    combat, action = _neutralize_fight(enemy_hp=1, vulnerable=False)
    state = open_state(combat, episode_id=_EPISODE, player_id=_PLAYER)
    result = simulate(state, action)
    outcome = result.outcomes[0]
    assert outcome.halt == "combat_over"
    assert result.meta.combat_over is True
    assert result.meta.player_won is True
    finished = outcome.state
    snapshot = _counter_snapshot(finished.combat)
    before = rng_cursors(finished.combat)
    card_ref = f"sim:card:{combat.hand[0].instance_id}"
    later_actions = (
        action,
        EndTurn(),
        PlayCard(card_ref=card_ref, target_ref="sim:enemy:0"),
        UsePotion(potion_ref="sim:potion:0:BlockPotion"),
        SelectCards(card_refs=(card_ref,)),
        ConfirmSelection(),
        SkipSelection(),
    )
    for later in later_actions:
        rejected = simulate(finished, later)
        _assert_rejected(rejected, later, before)
        assert finished.combat is outcome.state.combat
    _assert_counters_same(finished.combat, snapshot)
    assert finished.combat.is_over is True
    assert finished.combat.player_won is True


def test_simulate_raises_when_apply_rejects_a_legal_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sts2_env.agents.adapters.transition.apply",
        lambda *_args, **_kwargs: False,
    )
    combat = _bare()
    _add_enemy(combat)
    state = open_state(combat)
    with pytest.raises(RuntimeError, match="legal action"):
        simulate(state, EndTurn())
    assert state.combat is combat
