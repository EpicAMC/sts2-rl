"""``play_combat`` records each applied decision and does not build a gym env."""

from __future__ import annotations

import json

import pytest

import sts2_env.potions.all  # noqa: F401
from sts2_env.agents.actions import EndTurn, PlayCard
from sts2_env.agents.play import play_combat
from sts2_env.agents.policies.heuristic import HeuristicCombatAgent
from sts2_env.agents.record import SIMULATOR_CONTENT_REVISION, decision_from_dict
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CardId, CombatSide
from sts2_env.core.rng import Rng
from sts2_env.monsters.intents import attack_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState


class _End:
    def act(self, decision):
        return EndTurn()


class _Illegal:
    def act(self, decision):
        return PlayCard(card_ref="sim:card:missing", target_ref=None)


def _combat(*, hand: list, enemy_hp: int) -> CombatState:
    combat = CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[],
        rng_seed=1,
        character_id="Ironclad",
    )
    combat.hand = hand
    combat.energy = 3
    move = MoveState("HIT", lambda _combat: None, [attack_intent(6)], follow_up_id="HIT")
    enemy = Creature(max_hp=enemy_hp, current_hp=enemy_hp, side=CombatSide.ENEMY, monster_id="JAW_WORM")
    combat.add_enemy(enemy, MonsterAI({move.state_id: move}, move.state_id, Rng(1)))
    return combat


def test_play_combat_records_the_killing_strike_and_keeps_both_refs(tmp_path) -> None:
    strike_a = create_card(CardId.STRIKE_IRONCLAD)
    strike_b = create_card(CardId.STRIKE_IRONCLAD)
    combat = _combat(hand=[strike_a, strike_b], enemy_hp=1)
    log_path = tmp_path / "fight.decisions.jsonl"
    records = play_combat(
        combat,
        HeuristicCombatAgent(),
        episode_id="sim-kill",
        agent_name="heuristic",
        record_path=log_path,
    )
    assert combat.is_over
    assert len(records) >= 1
    chosen = records[0].chosen
    assert isinstance(chosen, PlayCard)
    assert chosen.card_ref == f"sim:card:{strike_a.instance_id}"
    hand_refs = [card.ref for card in records[0].state.hand]
    assert f"sim:card:{strike_a.instance_id}" in hand_refs
    assert f"sim:card:{strike_b.instance_id}" in hand_refs
    assert len(set(hand_refs)) == len(hand_refs)
    assert records[0].episode_id == "sim-kill"
    assert records[0].source == "simulator"
    assert records[0].content_revision == SIMULATOR_CONTENT_REVISION
    assert records[0].agent == "heuristic"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(records)
    loaded = [decision_from_dict(json.loads(line)) for line in lines]
    assert loaded[0].chosen == records[0].chosen
    assert [row.decision_index for row in loaded] == list(range(len(loaded)))


def test_play_combat_does_not_ask_a_finished_fight() -> None:
    combat = _combat(hand=[], enemy_hp=10)
    combat.is_over = True

    class _Boom:
        def act(self, decision):
            raise AssertionError("a finished fight has no decision")

    assert play_combat(combat, _Boom(), episode_id="sim-over") == []


def test_play_combat_rejects_an_illegal_action_before_writing(tmp_path) -> None:
    combat = _combat(hand=[create_card(CardId.DEFEND_IRONCLAD)], enemy_hp=40)
    log_path = tmp_path / "illegal.decisions.jsonl"
    with pytest.raises(ValueError, match="illegal"):
        play_combat(combat, _Illegal(), episode_id="sim-bad", record_path=log_path)
    assert log_path.read_text(encoding="utf-8") == ""
    assert not combat.is_over


def test_play_combat_appends_lines_until_the_decision_cap(tmp_path) -> None:
    combat = _combat(hand=[], enemy_hp=40)
    log_path = tmp_path / "capped.decisions.jsonl"
    with pytest.raises(RuntimeError, match="3 decisions"):
        play_combat(
            combat,
            _End(),
            episode_id="sim-cap",
            record_path=log_path,
            max_decisions=3,
        )
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [line["decision_index"] for line in lines] == [0, 1, 2]
    assert {line["episode_id"] for line in lines} == {"sim-cap"}
    assert [line["chosen"]["kind"] for line in lines] == ["end_turn", "end_turn", "end_turn"]
