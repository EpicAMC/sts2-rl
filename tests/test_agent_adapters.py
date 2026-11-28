"""Adapter pins for the combat decision, including the stage 3 legality walk."""

from __future__ import annotations

import numpy as np
import pytest

import sts2_env.potions.all  # noqa: F401  (registers potion models)
from sts2_env.agents.actions import ConfirmSelection, EndTurn, PlayCard, SelectCards, SkipSelection, UsePotion
from sts2_env.agents.adapters.bridge import decision_from_bridge, to_client_payload
from sts2_env.agents.adapters.integer import action_from_index, mask_from_legal
from sts2_env.agents.adapters.simulator import apply, decision_from_combat
from sts2_env.agents.adapters.vector import MISSING_VALUE, encode_view, encode_view_legacy_bridge
from sts2_env.agents.adapters._commands import simulator_command
from sts2_env.agents.policies.heuristic import HeuristicCombatAgent
from sts2_env.agents.policies.maskable_ppo import MaskablePPOCombatAgent
from sts2_env.agents.policies.random import RandomCombatAgent
from sts2_env.agents.record import decision_to_dict
from sts2_env.bridge.state_adapter import StateAdapter
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.cli.play_run import describe_action
from sts2_env.core.constants import MAX_ENEMIES, MAX_HAND_SIZE
from sts2_env.run.run_manager import RunManager
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CardId, CombatSide, IntentType, TargetType
from sts2_env.core.rng import Rng
from sts2_env.gym_env.action_space import get_action_mask
from sts2_env.gym_env.observation import INTENT_TYPES, _ENEMY_INTENT_SLOT_OFFSETS
from sts2_env.monsters.intents import attack_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState
from sts2_env.potions.base import create_potion


class _Pick:
    def __init__(self, index: int) -> None:
        self._index = index

    def choice(self, seq):
        return seq[self._index]


def _bare() -> CombatState:
    return CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[],
        rng_seed=1,
        character_id="Ironclad",
    )


def _add_enemy(combat: CombatState, *, hp: int, alive: bool, seed: int, name: str = "JAW_WORM") -> Creature:
    move = MoveState(f"HIT{seed}", lambda _combat: None, [attack_intent(6)])
    ai = MonsterAI({move.state_id: move}, move.state_id, Rng(seed))
    enemy = Creature(max_hp=hp, current_hp=hp, side=CombatSide.ENEMY, monster_id=name)
    combat.add_enemy(enemy, ai)
    if not alive:
        enemy.current_hp = 0
    return enemy


def _open_combat() -> tuple[CombatState, object, object]:
    strike_a = create_card(CardId.STRIKE_IRONCLAD)
    strike_b = create_card(CardId.STRIKE_IRONCLAD)
    defend = create_card(CardId.DEFEND_IRONCLAD)
    curse = create_card(CardId.ASCENDERS_BANE)
    combat = _bare()
    combat.hand = [strike_a, strike_b, defend, curse]
    combat.energy = 3
    combat.stars = 1
    combat.potions = [
        create_potion("BlockPotion", slot=0),
        create_potion("FirePotion", slot=1),
    ]
    _add_enemy(combat, hp=40, alive=True, seed=1)
    _add_enemy(combat, hp=20, alive=False, seed=2)
    return combat, strike_a, strike_b


def _assert_masks_match(combat: CombatState):
    decision = decision_from_combat(combat, episode_id="gym-mask")
    expected = get_action_mask(combat)
    actual = mask_from_legal(decision.legal_actions, decision.state)
    np.testing.assert_array_equal(actual, expected)
    for index in np.where(expected == 1)[0]:
        assert action_from_index(int(index), decision) is not None
    return decision


def _bridge_payload() -> dict:
    return {
        "type": "combat_action",
        "player": {
            "hp": 70,
            "max_hp": 80,
            "block": 5,
            "energy": 2,
            "max_energy": 3,
            "stars": 4,
            "powers": [{"id": "Strength", "amount": 2}],
        },
        "hand": [
            {
                "id": "STRIKE_IRONCLAD",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
                "base_damage": 6,
                "base_block": 0,
            },
            {
                "id": "STRIKE_IRONCLAD",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
                "base_damage": 6,
                "base_block": 0,
            },
            {
                "id": "DEFEND_IRONCLAD",
                "cost": 1,
                "type": "Skill",
                "target": "Self",
                "playable": True,
                "base_block": 5,
            },
            {
                "id": "ASCENDERS_BANE",
                "cost": -1,
                "type": "Curse",
                "target": "None",
                "playable": False,
            },
        ],
        "enemies": [
            {
                "id": "JAW_WORM",
                "hp": 30,
                "max_hp": 30,
                "block": 0,
                "is_alive": True,
                "intent": "ATTACK",
                "intent_damage": 6,
                "powers": [{"id": "VULNERABLE", "amount": 1}],
            },
            {
                "id": "JAW_WORM",
                "hp": 0,
                "max_hp": 10,
                "block": 0,
                "is_alive": False,
                "intent": "ATTACK",
                "intent_damage": 4,
                "intent_hits": 1,
            },
        ],
        "potions": [
            {"slot": 0, "id": "BlockPotion", "usage": "CombatOnly", "target": "Self", "can_use": True},
            {
                "slot": 1,
                "id": "FirePotion",
                "usage": "AnyTime",
                "target": "AnyEnemy",
                "requires_target": True,
                "can_use": True,
            },
            {"slot": 2, "id": "FairyInABottle", "usage": "Automatic", "target": "Self", "can_use": True},
        ],
        "draw_pile_count": 5,
        "discard_pile_count": 2,
        "exhaust_pile_count": 1,
        "draw_pile": ["DEFEND_IRONCLAD", "STRIKE_IRONCLAD"],
        "discard_pile": ["BASH"],
        "round": 2,
    }


def test_random_agent_play_uses_the_card_instance_ref() -> None:
    combat, _strike_a, _strike_b = _open_combat()
    decision = decision_from_combat(combat, episode_id="gym-123")
    play_index = next(
        index for index, row in enumerate(decision.legal_actions) if isinstance(row.action, PlayCard)
    )
    action = RandomCombatAgent(rng=_Pick(play_index)).act(decision)

    assert isinstance(action, PlayCard)
    instance_id = int(action.card_ref.removeprefix("sim:card:"))
    card = next(card for card in combat.hand if card.instance_id == instance_id)
    command = simulator_command(combat, action)
    assert command is not None
    assert command.op == "play_card"
    assert command.hand_index == combat.hand.index(card)
    assert action.card_ref == f"sim:card:{card.instance_id}"


def test_command_index_follows_a_card_after_the_hand_moves() -> None:
    combat, strike_a, strike_b = _open_combat()
    action = PlayCard(
        card_ref=f"sim:card:{strike_a.instance_id}",
        target_ref=f"sim:enemy:{combat.enemies[0].combat_id}",
    )
    combat.hand[0], combat.hand[1] = combat.hand[1], combat.hand[0]

    command = simulator_command(combat, action)
    assert command is not None
    assert command.hand_index == 1
    assert action.card_ref == f"sim:card:{strike_a.instance_id}"
    assert apply(combat, action) is True
    assert strike_a not in combat.hand
    assert strike_b in combat.hand


def test_mask_matches_get_action_mask_for_targeted_curse_and_potion() -> None:
    combat, strike_a, _strike_b = _open_combat()
    decision = _assert_masks_match(combat)

    curse = next(card for card in decision.state.hand if card.type_id == "ASCENDERS_BANE")
    assert curse.playable is False
    assert not any(
        isinstance(row.action, PlayCard) and row.action.card_ref == curse.ref
        for row in decision.legal_actions
    )
    play = next(
        row for row in decision.legal_actions
        if isinstance(row.action, PlayCard) and row.action.card_ref == f"sim:card:{strike_a.instance_id}"
    )
    assert play.energy_cost == combat.modified_card_cost(combat.primary_player, strike_a)
    assert play.star_cost == combat.modified_star_cost(combat.primary_player, strike_a)
    assert decision.state.stars == 1
    assert any(
        isinstance(row.action, UsePotion) and row.energy_cost is None and row.star_cost is None
        for row in decision.legal_actions
    )

    combat.request_card_choice(
        prompt="Discard a card",
        cards=[strike_a, combat.hand[1]],
        source_pile="hand",
        resolver=lambda _selected: None,
    )
    choice = _assert_masks_match(combat)
    assert choice.state.choice is not None
    assert choice.legal_actions
    assert all(
        isinstance(row.action, (SelectCards, ConfirmSelection, SkipSelection))
        for row in choice.legal_actions
    )


def test_mask_matches_for_multiselect_long_hand_and_ally_target() -> None:
    cards = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(3)]
    combat = _bare()
    combat.hand = list(cards)
    combat.energy = 3
    _add_enemy(combat, hp=30, alive=True, seed=3)
    combat.request_multi_card_choice(
        prompt="Choose cards",
        cards=cards,
        source_pile="hand",
        resolver=lambda _selected: None,
        min_count=1,
        max_count=2,
    )
    _assert_masks_match(combat)
    combat.resolve_pending_choice(0)
    combat.resolve_pending_choice(1)
    saturated = _assert_masks_match(combat)
    blocked = f"sim:card:{cards[2].instance_id}"
    assert all(blocked not in row.action.card_refs for row in saturated.legal_actions if isinstance(row.action, SelectCards))

    long = _bare()
    long.hand = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(MAX_HAND_SIZE + 2)]
    long.energy = 20
    _add_enemy(long, hp=30, alive=True, seed=4)
    long_decision = _assert_masks_match(long)
    assert any(
        isinstance(row.action, PlayCard) and row.zone_index is not None and row.zone_index >= MAX_HAND_SIZE
        for row in long_decision.legal_actions
    )

    ally_fight = _bare()
    ally_card = create_card(CardId.DEFEND_IRONCLAD)
    ally_card.target_type = TargetType.ANY_ALLY
    ally_fight.hand = [ally_card, create_card(CardId.STRIKE_IRONCLAD)]
    ally_fight.energy = 3
    ally = Creature(max_hp=70, current_hp=70, side=CombatSide.PLAYER, is_player=True)
    ally_fight.add_ally_player(ally)
    _add_enemy(ally_fight, hp=30, alive=True, seed=5)
    ally_decision = _assert_masks_match(ally_fight)
    assert any(
        isinstance(row.action, PlayCard) and (row.action.target_ref or "").startswith("sim:player:")
        for row in ally_decision.legal_actions
    )


def test_legacy_bridge_encoder_matches_state_adapter_bytes() -> None:
    payload = _bridge_payload()
    decision = decision_from_bridge(payload, episode_id="bridge-1")
    expected = StateAdapter().encode_observation(payload)
    actual = encode_view_legacy_bridge(decision.state)
    np.testing.assert_array_equal(actual, expected)

    fresh = encode_view(decision.state)
    assert decision.state.stars == 4
    assert fresh[4] == pytest.approx(4 / 5)
    assert actual[4] == pytest.approx(2 / 20)
    assert fresh[4] == pytest.approx(decision.state.stars / 5)
    bare = decision_from_bridge(
        {"type": "combat_action", "player": {"hp": 10, "max_hp": 10, "block": 0, "energy": 0, "max_energy": 3}},
        episode_id="bridge-missing",
    )
    assert bare.state.stars is None
    assert encode_view(bare.state)[4] == MISSING_VALUE

    bridge_mask = mask_from_legal(decision.legal_actions, decision.state)
    np.testing.assert_array_equal(bridge_mask, StateAdapter().compute_action_mask(payload))
    assert decision.state.draw_ids == ("DEFEND_IRONCLAD", "STRIKE_IRONCLAD")
    assert decision.state.hand[0].type_id == decision.state.hand[1].type_id
    assert decision.state.hand[0].ref != decision.state.hand[1].ref
    play = next(row for row in decision.legal_actions if isinstance(row.action, PlayCard))
    assert play.star_cost is None
    assert play.energy_cost == 1
    wire = to_client_payload(decision.state, PlayCard(card_ref=decision.state.hand[1].ref, target_ref=decision.state.enemies[0].ref))
    assert wire == {"action": "play", "card_index": 1, "target_index": 0}


def test_bridge_card_select_keeps_duplicate_strikes_apart() -> None:
    payload = {
        "type": "card_select",
        "cards": [
            {"id": "STRIKE_IRONCLAD", "type": "Attack"},
            {"id": "STRIKE_IRONCLAD", "type": "Attack"},
            {"id": "DEFEND_IRONCLAD", "type": "Skill"},
        ],
        "min_select": 2,
        "max_select": 2,
        "prompt": "Choose cards",
    }
    decision = decision_from_bridge(payload, episode_id="bridge-select")
    action = HeuristicCombatAgent().act(decision)
    first, second, _third = decision.state.choice.cards
    assert first.type_id == second.type_id
    assert first.ref != second.ref
    assert action == SelectCards(card_refs=(first.ref, second.ref))
    assert to_client_payload(decision.state, action) == {"action": "choose", "indexes": [0, 1]}


def test_maskable_ppo_agent_delegates_a_card_menu() -> None:
    payload = {
        "type": "card_select",
        "cards": [{"id": "STRIKE_IRONCLAD", "type": "Attack"}],
        "min_select": 1,
        "max_select": 1,
    }
    decision = decision_from_bridge(payload, episode_id="bridge-ppo")

    class _Boom:
        def predict(self, *_args, **_kwargs):
            raise AssertionError("predict should not see a card menu")

    action = MaskablePPOCombatAgent(_Boom()).act(decision)
    assert action == SelectCards(card_refs=(decision.state.choice.cards[0].ref,))


def test_maskable_ppo_agent_maps_a_gym_index_back_to_end_turn() -> None:
    combat, _strike_a, _strike_b = _open_combat()
    decision = decision_from_combat(combat, episode_id="gym-ppo")

    class _End:
        def predict(self, obs, action_masks, deterministic):
            assert obs.shape == (217,)
            assert action_masks[0] == 1
            return np.array(0), None

    assert MaskablePPOCombatAgent(_End()).act(decision) == EndTurn()


def test_heuristic_plays_a_killing_attack_before_an_earlier_skill() -> None:
    combat = _bare()
    defend = create_card(CardId.DEFEND_IRONCLAD)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    combat.hand = [defend, strike]
    combat.energy = 3
    enemy = _add_enemy(combat, hp=6, alive=True, seed=6)
    decision = decision_from_combat(combat, episode_id="gym-heuristic")
    action = HeuristicCombatAgent().act(decision)
    assert action == PlayCard(
        card_ref=f"sim:card:{strike.instance_id}",
        target_ref=f"sim:enemy:{enemy.combat_id}",
    )


class _DictHost:
    def __init__(self, combat: CombatState) -> None:
        self._combat = combat
        self._selected_combat_player_id = None


def test_one_walk_feeds_the_mask_and_the_cli_dicts() -> None:
    """Stage 3: the gym mask and the run dicts are the same legal rows.

    The fixture covers an ally target, a multi-select, a targeted potion, a
    hand longer than 10, a random-enemy card, and a finished fight.
    """

    combat = _bare()
    strike = create_card(CardId.STRIKE_IRONCLAD)
    defend = create_card(CardId.DEFEND_IRONCLAD)
    boomerang = create_card(CardId.SWORD_BOOMERANG)
    combat.hand = [strike, defend, boomerang]
    combat.energy = 3
    combat.potions = [
        create_potion("BlockPotion", slot=0),
        create_potion("FirePotion", slot=1),
    ]
    enemy = _add_enemy(combat, hp=40, alive=True, seed=8)
    host = _DictHost(combat)
    actions = RunManager._actions_combat(host)
    assert actions == [
        {"action": "end_turn"},
        {
            "action": "use_potion",
            "player_id": 1,
            "slot_index": 0,
            "potion_id": "BlockPotion",
        },
        {
            "action": "use_potion",
            "player_id": 1,
            "slot_index": 1,
            "potion_id": "FirePotion",
            "target_index": 0,
            "target_name": enemy.monster_id,
        },
        {
            "action": "play_card",
            "player_id": 1,
            "hand_index": 0,
            "card_id": "STRIKE_IRONCLAD",
            "cost": strike.cost,
            "target_index": 0,
            "target_name": enemy.monster_id,
        },
        {
            "action": "play_card",
            "player_id": 1,
            "hand_index": 1,
            "card_id": "DEFEND_IRONCLAD",
            "cost": defend.cost,
            "target_index": None,
        },
        {
            "action": "play_card",
            "player_id": 1,
            "hand_index": 2,
            "card_id": "SWORD_BOOMERANG",
            "cost": boomerang.cost,
            "target_index": None,
        },
    ]
    assert describe_action(actions[0]) == "End turn"
    assert describe_action(actions[1]) == "Use Block Potion from slot 0"
    assert describe_action(actions[2]) == "Use Fire Potion from slot 1 -> Jaw Worm"
    assert describe_action(actions[3]) == "Play Strike Ironclad from hand[0] -> Jaw Worm"
    assert describe_action(actions[4]) == "Play Defend Ironclad from hand[1]"
    assert describe_action(actions[5]) == "Play Sword Boomerang from hand[2]"

    decision = _assert_masks_match(combat)
    boomerang_row = next(
        row for row in decision.legal_actions
        if isinstance(row.action, PlayCard) and row.action.card_ref == f"sim:card:{boomerang.instance_id}"
    )
    assert boomerang_row.action.target_ref is None
    mask = get_action_mask(combat)
    assert mask[1 + 2] == 1
    targeted = 1 + MAX_HAND_SIZE + 2 * MAX_ENEMIES
    assert int(mask[targeted:targeted + MAX_ENEMIES].sum()) == 0

    ally = Creature(max_hp=70, current_hp=70, side=CombatSide.PLAYER, is_player=True)
    combat.add_ally_player(ally)
    ally_card = create_card(CardId.DEFEND_IRONCLAD)
    ally_card.target_type = TargetType.ANY_ALLY
    combat.hand.append(ally_card)
    ally_actions = RunManager._actions_combat(host)
    ally_play = next(action for action in ally_actions if action.get("card_id") == "DEFEND_IRONCLAD" and action.get("hand_index") == 3)
    assert ally_play["target_index"] == 0
    assert ally_play["target_name"] is None
    selected_player = next(action for action in ally_actions if action["action"] == "select_player" and action["selected"])
    assert describe_action(selected_player) == "Act as Ironclad player 1 [selected]"
    assert selected_player["player_index"] == 0
    assert selected_player["character_id"] == "Ironclad"
    assert any(action["action"] == "select_player" and action["player_id"] != 1 for action in ally_actions)
    ally_decision = _assert_masks_match(combat)
    assert any(
        isinstance(row.action, PlayCard) and (row.action.target_ref or "").startswith("sim:player:")
        for row in ally_decision.legal_actions
    )

    long = _bare()
    long.hand = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(MAX_HAND_SIZE + 2)]
    long.energy = 20
    _add_enemy(long, hp=30, alive=True, seed=9)
    long_decision = _assert_masks_match(long)
    assert any(
        isinstance(row.action, PlayCard) and row.zone_index is not None and row.zone_index >= MAX_HAND_SIZE
        for row in long_decision.legal_actions
    )
    long_actions = RunManager._actions_combat(_DictHost(long))
    assert any(action.get("hand_index", -1) >= MAX_HAND_SIZE for action in long_actions)

    cards = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(3)]
    menu = _bare()
    menu.hand = list(cards)
    menu.energy = 3
    _add_enemy(menu, hp=30, alive=True, seed=10)
    menu.request_multi_card_choice(
        prompt="Choose cards",
        cards=cards,
        source_pile="hand",
        resolver=lambda _selected: None,
        min_count=1,
        max_count=2,
    )
    menu.resolve_pending_choice(0)
    menu.resolve_pending_choice(1)
    menu_actions = RunManager._actions_combat(_DictHost(menu))
    assert [action["index"] for action in menu_actions if action["action"] == "choose"] == [0, 1]
    assert menu_actions[0]["action"] == "confirm_choice"
    assert menu_actions[0]["prompt"] == "Choose cards"
    assert menu_actions[0]["selected_count"] == 2
    chosen = next(action for action in menu_actions if action["action"] == "choose" and action["index"] == 0)
    assert chosen["source_pile"] == "hand"
    assert chosen["selected"] is True
    assert chosen["cost"] == cards[0].cost
    assert describe_action(menu_actions[0]) == "Confirm / skip"
    assert describe_action(chosen) == "Choose Strike Ironclad from hand [selected]"
    menu_mask = get_action_mask(menu)
    assert menu_mask[0] == 1
    assert menu_mask[1] == 1
    assert menu_mask[2] == 1
    assert menu_mask[3] == 0
    _assert_masks_match(menu)

    combat.is_over = True
    assert RunManager._actions_combat(host) == []
    assert int(get_action_mask(combat).sum()) == 0


def test_snapshot_version_two_keeps_durable_refs_and_version_one_payloads() -> None:
    """Stage 4: a host ref survives a hand reorder. A message without one still mints."""

    minted = decision_from_bridge(
        {
            "type": "combat_action",
            "player": {"hp": 10, "max_hp": 10, "block": 0, "energy": 1, "max_energy": 3},
            "hand": [{
                "id": "STRIKE_IRONCLAD",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
            }],
            "enemies": [{
                "id": "JAW_WORM",
                "hp": 10,
                "max_hp": 10,
                "block": 0,
                "is_alive": True,
                "intent": "Attack",
            }],
        },
        episode_id="bridge-v1",
    )
    assert minted.state.hand[0].ref == "bridge:card:hand:0:STRIKE_IRONCLAD"
    assert minted.state.enemies[0].ref == "bridge:enemy:0:JAW_WORM"
    assert minted.state.player.ref == "bridge:player:0:player"
    assert minted.state.stars is None
    assert minted.state.relics is None
    assert minted.state.orbs == ()
    assert minted.state.hand[0].star_cost is None
    assert minted.state.hand[0].keywords == ()
    assert minted.state.hand[0].enchantments == ()
    assert minted.state.enemies[0].intents[0].intent == "Attack"

    payload = {
        "type": "combat_action",
        "snapshot_version": 2,
        "player": {
            "hp": 70,
            "max_hp": 70,
            "block": 0,
            "energy": 3,
            "max_energy": 3,
            "stars": 0,
            "ref": "bridge:player:1",
        },
        "hand": [
            {
                "id": "STRIKE_IRONCLAD",
                "ref": "bridge:card:7",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
                "base_damage": 6,
                "base_block": 0,
                "star_cost": -1,
                "keywords": ["Exhaust"],
                "enchantments": [{"id": "Nimble", "amount": 2}],
            },
            {
                "id": "STRIKE_IRONCLAD",
                "ref": "bridge:card:8",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
                "base_damage": 6,
            },
        ],
        "enemies": [{
            "id": "JAW_WORM",
            "ref": "bridge:enemy:3",
            "hp": 40,
            "max_hp": 40,
            "block": 0,
            "is_alive": True,
            "intent": "ATTACK",
            "intent_damage": 11,
            "intent_hits": 1,
            "intents": [
                {"intent": "ATTACK", "damage": 11, "hits": 1},
                {"intent": "BUFF"},
            ],
        }],
        "potions": [{
            "slot": 0,
            "id": "BlockPotion",
            "usage": "CombatOnly",
            "target": "Self",
            "can_use": True,
        }],
        "relics": ["RING_OF_THE_SNAKE"],
        "orbs": [],
        "round": 1,
    }
    decision = decision_from_bridge(payload, episode_id="bridge-v2")
    first, second = decision.state.hand
    assert (first.ref, second.ref) == ("bridge:card:7", "bridge:card:8")
    assert first.keywords == ("Exhaust",)
    assert first.enchantments == (("Nimble", 2),)
    assert first.star_cost == -1
    assert second.star_cost is None
    assert second.keywords == ()
    assert decision.state.stars == 0
    assert decision.state.relics == ("RING_OF_THE_SNAKE",)
    assert decision.state.orbs == ()
    assert decision.state.player.ref == "bridge:player:1"
    assert decision.state.enemies[0].ref == "bridge:enemy:3"
    assert [intent.intent for intent in decision.state.enemies[0].intents] == ["ATTACK", "BUFF"]
    play = next(
        row for row in decision.legal_actions
        if isinstance(row.action, PlayCard) and row.action.card_ref == "bridge:card:7"
    )
    assert play.star_cost == -1
    assert play.energy_cost == 1
    assert decision.state.potions[0].ref == "bridge:potion:0:BlockPotion"

    swapped = dict(payload)
    swapped["hand"] = [payload["hand"][1], payload["hand"][0]]
    moved = decision_from_bridge(swapped, episode_id="bridge-v2")
    assert moved.state.hand[0].ref == "bridge:card:8"
    assert to_client_payload(
        moved.state,
        PlayCard(card_ref="bridge:card:7", target_ref="bridge:enemy:3"),
    ) == {"action": "play", "card_index": 1, "target_index": 0}

    legacy = encode_view_legacy_bridge(decision.state)
    np.testing.assert_array_equal(legacy, StateAdapter().encode_observation(payload))
    fresh = encode_view(decision.state)
    assert fresh[4] == 0.0
    # encode_view: 5 player scalars, 6 powers, 10 hand slots, 6 pile counts.
    buff_at = 67 + _ENEMY_INTENT_SLOT_OFFSETS[1] + list(INTENT_TYPES).index(IntentType.BUFF)
    assert fresh[buff_at] == 1.0
    assert legacy[buff_at] == 0.0

    record = decision_to_dict(decision, chosen=EndTurn(), decision_index=0)
    assert record["schema_version"] == 1
    assert record["state"]["hand"][0]["ref"] == "bridge:card:7"
    assert record["state"]["hand"][1]["ref"] == "bridge:card:8"

    menu = decision_from_bridge(
        {
            "type": "card_select",
            "snapshot_version": 2,
            "cards": [
                {"id": "STRIKE_IRONCLAD", "ref": "bridge:card:7", "type": "Attack"},
                {"id": "STRIKE_IRONCLAD", "ref": "bridge:card:8", "type": "Attack"},
            ],
            "min_select": 1,
            "max_select": 1,
        },
        episode_id="bridge-v2",
    )
    action = HeuristicCombatAgent().act(menu)
    assert action == SelectCards(card_refs=("bridge:card:7",))
    assert to_client_payload(menu.state, action) == {"action": "choose", "index": 0}
