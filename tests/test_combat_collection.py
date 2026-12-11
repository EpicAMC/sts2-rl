"""Human and heuristic combats share one decision log and one summary log."""

from __future__ import annotations

import json
from dataclasses import replace

import sts2_env.potions.all  # noqa: F401
from agents.minimum_overblock_agent import MinimumOverblockAgent
from sts2_env.agents.adapters import decision_from_combat
from sts2_env.agents.record import decision_from_dict
from sts2_env.cards.factory import create_card
from sts2_env.collection.click import combat_action_from_click, is_logged_combat_action
from sts2_env.collection.deck import (
    build_silent_deck,
    extra_card_bounds,
    reward_upgrade_chance,
)
from sts2_env.collection.encounters import describe_setup, pilot_encounters, sample_encounter
from sts2_env.collection.fight import (
    DRAW_ORDERS_PER_FIGHT,
    build_pilot_combat,
    collect_episodes,
    play_logged_combat,
    snapshot_deck,
    summary_for_combat,
)
from sts2_env.collection.log import (
    SOURCE_HUMAN,
    SOURCE_MINIMUM_OVERBLOCK,
    CombatLogger,
    new_episode_id,
)
from sts2_env.core.card_pools import COLORLESS_CARD_POOL, SILENT_CARD_POOL
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CardId, CardRarity, CombatSide, RoomType
from sts2_env.core.rng import Rng
from sts2_env.monsters.intents import attack_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState
from sts2_env.run.run_manager import RunManager
from sts2_env.web.play_run import RunSession

_SILENT_IDS = frozenset(card.name for card in SILENT_CARD_POOL)
_COLORLESS_IDS = frozenset(card.name for card in COLORLESS_CARD_POOL)
_STARTER_AND_BANE = 13


class _ScriptedRng:
    def __init__(self, ints: list[int], floats: list[float]) -> None:
        self._ints = list(ints)
        self._floats = list(floats)

    def next_int(self, low: int, high: int) -> int:
        if self._ints:
            return self._ints.pop(0)
        return low

    def next_float(self, upper: float = 1.0) -> float:
        if self._floats:
            return self._floats.pop(0)
        return 0.0

    def choice(self, lst: list):
        return lst[self.next_int(0, len(lst) - 1)]


def _strike_fight(*, enemy_hp: int) -> CombatState:
    strike = create_card(CardId.STRIKE_SILENT)
    combat = CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[strike],
        rng_seed=1,
        character_id="Silent",
        ascension_level=10,
    )
    move = MoveState("HIT", lambda _combat: None, [attack_intent(6)], follow_up_id="HIT")
    enemy = Creature(
        max_hp=enemy_hp,
        current_hp=enemy_hp,
        side=CombatSide.ENEMY,
        monster_id="JAW_WORM",
    )
    combat.add_enemy(enemy, MonsterAI({move.state_id: move}, move.state_id, Rng(1)))
    combat.start_combat()
    return combat


def _attach_fight(session: RunSession, combat: CombatState) -> None:
    assert session.mgr is not None
    session.mgr._phase = RunManager.PHASE_COMBAT
    session.mgr._combat = combat
    session.mgr._combat_encounter_name = "setup_shrinker_beetle_weak"


def _play_index(session: RunSession) -> int:
    state = session.state()
    return next(action["index"] for action in state["actions"] if action["kind"] == "play_card")


def test_act_one_upgrade_chance_matches_ascension_ten_rewards() -> None:
    assert reward_upgrade_chance(CardRarity.COMMON, ascension=10, act_index=0) == 0.0
    assert reward_upgrade_chance(CardRarity.RARE, ascension=10, act_index=0) == 0.0
    assert reward_upgrade_chance(CardRarity.COMMON, ascension=10, act_index=1) == 0.125
    assert reward_upgrade_chance(CardRarity.RARE, ascension=10, act_index=1) == 0.0
    assert reward_upgrade_chance(CardRarity.UNCOMMON, ascension=0, act_index=1) == 0.25


def test_easy_deck_stays_inside_the_silent_pool_and_records_upgrades() -> None:
    upgraded = build_silent_deck(_ScriptedRng([1], [0.9, 0.0]), pool="easy", act_index=0)
    assert len(upgraded) == _STARTER_AND_BANE + 1
    assert upgraded[-1].upgraded is True
    assert all(not card.upgraded for card in upgraded[:-1])

    duplicates = build_silent_deck(
        _ScriptedRng([3], [0.9, 0.9, 0.9, 0.5, 0.5, 0.5]),
        pool="easy",
    )
    extras = duplicates[_STARTER_AND_BANE:]
    assert len(extras) == 3
    assert len({card.card_id for card in extras}) == 1
    assert extras[0].card_id.name not in _COLORLESS_IDS
    assert extras[0].card_id.name in _SILENT_IDS

    sampled = build_silent_deck(Rng(11), pool="easy")
    assert _STARTER_AND_BANE <= len(sampled) <= _STARTER_AND_BANE + 3
    for card in sampled:
        assert card.card_id.name == "ASCENDERS_BANE" or card.card_id.name in _SILENT_IDS
        assert card.card_id.name not in _COLORLESS_IDS
    assert extra_card_bounds("easy") == (0, 3)
    assert extra_card_bounds("hard") == (0, 6)
    assert extra_card_bounds("elite") == (0, 6)


def test_generated_decks_never_hold_multiplayer_only_cards() -> None:
    from sts2_env.cards.factory import is_multiplayer_only_card

    silent_multiplayer_only = [card for card in SILENT_CARD_POOL if is_multiplayer_only_card(card)]
    assert CardId.BLADE_SYMPHONY in silent_multiplayer_only
    for pool in ("easy", "hard", "elite", "boss"):
        for seed in range(300):
            deck = build_silent_deck(Rng(seed), pool=pool)
            bad = [card.card_id.name for card in deck if is_multiplayer_only_card(card.card_id)]
            assert not bad, f"{pool} seed {seed}: {bad}"


def test_pilot_encounters_are_the_two_easy_pools() -> None:
    entries = pilot_encounters()
    assert entries
    assert {entry.region for entry in entries} == {"overgrowth", "underdocks"}
    assert {entry.pool for entry in entries} == {"easy"}
    names = {entry.name for entry in entries}
    assert "shrinker_beetle_weak" in names
    assert "corpse_slugs_weak" in names
    assert "cubex_construct_normal" not in names
    drawn = sample_encounter(Rng(3))
    assert drawn in entries
    assert describe_setup("setup_shrinker_beetle_weak") == (
        "shrinker_beetle_weak",
        "easy",
        "overgrowth",
    )
    assert describe_setup("setup_seapunk_weak") == ("seapunk_weak", "easy", "underdocks")


def test_pilot_combat_is_silent_ascension_ten_and_repeatable() -> None:
    first = build_pilot_combat(Rng(5))
    second = build_pilot_combat(Rng(5))
    assert first.encounter == second.encounter
    assert first.deck == second.deck
    combat = first.combat
    assert combat.ascension_level == 10
    assert combat.current_player_state.player_state.character_id == "Silent"
    assert combat.player.max_hp == 70
    assert combat.player.current_hp == 70
    assert combat.enemies
    assert not combat.is_over
    assert all(potion is None for potion in combat.potions)
    assert first.encounter.pool == "easy"
    assert first.encounter.region in {"overgrowth", "underdocks"}
    assert _STARTER_AND_BANE <= len(first.deck) <= _STARTER_AND_BANE + 3
    assert all(isinstance(upgraded, bool) for _, upgraded in first.deck)


def test_heuristic_and_human_rows_share_one_schema(tmp_path) -> None:
    combat = _strike_fight(enemy_hp=1)
    logger = CombatLogger(tmp_path / "overblock.jsonl", source=SOURCE_MINIMUM_OVERBLOCK)
    summary = play_logged_combat(
        combat,
        MinimumOverblockAgent(),
        logger,
        episode_id="episode-overblock",
        encounter="shrinker_beetle_weak",
        encounter_pool="easy",
        region="overgrowth",
        deck=(("STRIKE_SILENT", False),),
    )
    logger.close()
    lines = (tmp_path / "overblock.jsonl").read_text(encoding="utf-8").splitlines()
    payloads = [json.loads(line) for line in lines]
    decisions = [row for row in payloads if row["schema"] == "combat_decision"]
    summaries = [row for row in payloads if row["schema"] == "combat_summary"]
    assert decisions
    assert len(summaries) == 1
    loaded = decision_from_dict(decisions[0])
    assert loaded.episode_id == "episode-overblock"
    assert loaded.source == SOURCE_MINIMUM_OVERBLOCK
    assert loaded.agent == SOURCE_MINIMUM_OVERBLOCK
    assert loaded.state.source == "simulator"
    assert "upgraded" in decisions[0]["state"]["hand"][0]
    assert summaries[0]["episode_id"] == summary.episode_id
    assert summaries[0]["source"] == SOURCE_MINIMUM_OVERBLOCK
    assert summaries[0]["victory"] is True
    assert summaries[0]["hp_loss"] == summaries[0]["starting_hp"] - summaries[0]["ending_hp"]
    assert summaries[0]["encounter_pool"] == "easy"
    assert {row["episode_id"] for row in payloads} == {"episode-overblock"}
    assert payloads[-1]["schema"] == "combat_summary"
    assert all(row["terminal_hp_loss"] == summaries[0]["hp_loss"] for row in decisions)

    human = CombatLogger(None, source=SOURCE_HUMAN)
    human_row = human.record_decision(loaded.decision, loaded.chosen)
    assert human_row.keys() == decisions[0].keys()
    assert human_row["state"].keys() == decisions[0]["state"].keys()
    assert human_row["chosen"].keys() == decisions[0]["chosen"].keys()
    human_summary = human.record_combat_summary(
        replace(summary, source=SOURCE_HUMAN, episode_id="episode-human")
    )
    assert human_summary.keys() == summaries[0].keys()


def test_decision_rows_wait_for_the_summary_hp_loss(tmp_path) -> None:
    path = tmp_path / "overblock.jsonl"
    logger = CombatLogger(path, source=SOURCE_MINIMUM_OVERBLOCK)
    combat = _strike_fight(enemy_hp=40)
    decision = decision_from_combat(combat, episode_id="episode-open")
    chosen = MinimumOverblockAgent().act(decision)
    row = logger.record_decision(decision, chosen)
    assert logger.records == [row]
    assert path.read_text(encoding="utf-8") == ""

    combat.player.current_hp = 61
    summary = logger.record_combat_summary(
        summary_for_combat(
            combat,
            episode_id="episode-open",
            source=SOURCE_MINIMUM_OVERBLOCK,
            encounter="shrinker_beetle_weak",
            encounter_pool="easy",
            starting_hp=70,
        )
    )
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["schema"] for line in lines] == ["combat_decision", "combat_summary"]
    assert summary["hp_loss"] == 9
    assert lines[0]["terminal_hp_loss"] == 9
    assert row["terminal_hp_loss"] == 9
    assert decision_from_dict(lines[0]).episode_id == "episode-open"

    logger.record_decision(decision_from_combat(combat, episode_id="episode-cut"), chosen)
    logger.close()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["episode_id"] == "episode-cut"
    assert lines[-1]["terminal_hp_loss"] is None


def test_select_player_and_noncombat_clicks_are_not_combat_records() -> None:
    assert is_logged_combat_action({"action": "play_card"})
    assert is_logged_combat_action({"action": "end_turn"})
    assert is_logged_combat_action({"action": "choose"})
    assert not is_logged_combat_action({"action": "select_player"})
    assert not is_logged_combat_action({"action": "move"})
    assert not is_logged_combat_action({"action": "pick_card"})
    assert not is_logged_combat_action({"action": "buy_potion"})
    assert combat_action_from_click(
        type("Decision", (), {"legal_actions": ()})(),
        {"action": "select_player", "player_id": 1},
        CombatState(player_hp=70, player_max_hp=70, deck=[], rng_seed=1, character_id="Silent"),
    ) is None


def test_web_session_logs_a_combat_play_and_skips_other_clicks(tmp_path) -> None:
    session = RunSession(record_path=tmp_path / "human.jsonl", source=SOURCE_HUMAN)
    state = session.start(character="Silent", seed=123, ascension=10)
    opening_id = session.episode_id
    assert opening_id
    assert session.logger.records == []
    assert state["actions"]
    session.take_action(0)
    assert session.logger.records == []

    fight = _strike_fight(enemy_hp=40)
    _attach_fight(session, fight)
    session.take_action(_play_index(session))
    assert session.logger.records
    played = session.logger.records[-1]
    assert played["schema"] == "combat_decision"
    assert played["schema_version"] == 1
    assert played["episode_id"] == opening_id
    assert played["source"] == SOURCE_HUMAN
    assert played["agent"] == SOURCE_HUMAN
    assert played["state"]["source"] == "simulator"
    assert played["chosen"]["kind"] == "play_card"
    assert played["legal_actions"]
    assert decision_from_dict(played).episode_id == opening_id

    session.mgr.get_available_actions = lambda: [{"action": "select_player", "player_id": 1}]
    before = len(session.logger.records)
    session.take_action(0)
    assert len(session.logger.records) == before
    del session.mgr.get_available_actions

    second = _strike_fight(enemy_hp=1)
    _attach_fight(session, second)
    session.take_action(_play_index(session))
    rows = session.logger.records
    assert rows[-1]["schema"] == "combat_summary"
    assert rows[-1]["episode_id"] != opening_id
    assert rows[-1]["source"] == SOURCE_HUMAN
    assert rows[-1]["encounter"] == "shrinker_beetle_weak"
    assert rows[-1]["encounter_pool"] == "easy"
    assert rows[-1]["region"] == "overgrowth"
    assert rows[-1]["victory"] is True
    assert rows[-1]["starting_hp"] >= rows[-1]["ending_hp"]
    assert rows[-1]["hp_loss"] == rows[-1]["starting_hp"] - rows[-1]["ending_hp"]
    assert rows[-1]["turns"] >= 1
    assert rows[-1]["deck"]
    assert "upgraded" in rows[-1]["deck"][0]
    decision_ids = {row["episode_id"] for row in rows if row["schema"] == "combat_decision"}
    assert opening_id in decision_ids
    assert rows[-1]["episode_id"] in decision_ids
    for row in rows:
        if row["schema"] != "combat_decision":
            continue
        if row["episode_id"] == opening_id:
            assert row["terminal_hp_loss"] is None
        else:
            assert row["terminal_hp_loss"] == rows[-1]["hp_loss"]
    text = (tmp_path / "human.jsonl").read_text(encoding="utf-8")
    assert "combat_decision" in text
    assert "combat_summary" in text
    session.logger.close()


def _opening_order(combat: CombatState) -> tuple[str, ...]:
    return tuple(card.card_id.name for card in list(combat.hand) + list(combat.draw_pile))


def _finish_draw(session: RunSession) -> None:
    assert session.mgr is not None
    index = session.mgr._draw_order_index
    steps = 0
    while (
        session.mgr.phase == RunManager.PHASE_COMBAT
        and session.mgr._draw_order_index == index
        and steps < 80
    ):
        combat = session.mgr.get_combat_state()
        assert combat is not None
        for enemy in combat.alive_enemies:
            enemy.current_hp = 1
        state = session.state()
        assert state["actions"]
        play = next((action["index"] for action in state["actions"] if action["kind"] == "play_card"), None)
        if play is None:
            play = next(
                (action["index"] for action in state["actions"] if action["kind"] == "end_turn"),
                state["actions"][0]["index"],
            )
        session.take_action(play)
        steps += 1
    assert session.mgr._draw_order_index != index or session.mgr.phase != RunManager.PHASE_COMBAT


def test_logged_pilot_episode_plays_three_draw_orders(tmp_path) -> None:
    summaries = collect_episodes(
        MinimumOverblockAgent(),
        source=SOURCE_MINIMUM_OVERBLOCK,
        episodes=1,
        path=tmp_path / "pilot.jsonl",
        seed=7,
    )
    assert len(summaries) == DRAW_ORDERS_PER_FIGHT
    assert len({summary.fight_id for summary in summaries}) == 1
    assert [summary.draw_index for summary in summaries] == [0, 1, 2]
    assert len({summary.episode_id for summary in summaries}) == DRAW_ORDERS_PER_FIGHT
    assert len({summary.deck for summary in summaries}) == 1
    assert len({(summary.encounter, summary.region, summary.encounter_pool) for summary in summaries}) == 1
    assert summaries[0].source == SOURCE_MINIMUM_OVERBLOCK
    assert summaries[0].encounter_pool == "easy"
    assert summaries[0].region in {"overgrowth", "underdocks"}
    lines = [json.loads(line) for line in (tmp_path / "pilot.jsonl").read_text(encoding="utf-8").splitlines()]
    openings: dict[str, tuple[str, ...]] = {}
    for line in lines:
        if line["schema"] != "combat_decision" or line["decision_index"] != 0:
            continue
        state = line["state"]
        openings[line["episode_id"]] = tuple(card["type_id"] for card in state["hand"]) + tuple(state["draw_ids"])
    assert set(openings) == {summary.episode_id for summary in summaries}
    assert len(set(openings.values())) >= 2
    summaries_rows = [line for line in lines if line["schema"] == "combat_summary"]
    assert [row["draw_index"] for row in summaries_rows] == [0, 1, 2]
    assert len({row["fight_id"] for row in summaries_rows}) == 1
    assert new_episode_id() != summaries[0].episode_id


def test_human_room_logs_three_draw_orders_of_one_fight(tmp_path) -> None:
    session = RunSession(record_path=tmp_path / "human.jsonl", source=SOURCE_HUMAN)
    session.start(character="Silent", seed=4, ascension=10, skip_neow=True)
    assert session.mgr is not None
    assert session.mgr.draw_orders_per_fight == DRAW_ORDERS_PER_FIGHT
    session.mgr._enter_combat(RoomType.MONSTER)
    starts = []
    for _ in range(DRAW_ORDERS_PER_FIGHT):
        combat = session.mgr.get_combat_state()
        assert combat is not None
        starts.append({
            "hp": combat.player.current_hp,
            "enemies": tuple((enemy.monster_id, enemy.max_hp, enemy.current_hp) for enemy in combat.enemies),
            "deck": snapshot_deck(combat),
            "order": _opening_order(combat),
        })
        _finish_draw(session)
    assert len({start["hp"] for start in starts}) == 1
    assert len({start["enemies"] for start in starts}) == 1
    assert len({start["deck"] for start in starts}) == 1
    assert len({start["order"] for start in starts}) >= 2
    rows = [row for row in session.logger.records if row["schema"] == "combat_summary"]
    assert [row["draw_index"] for row in rows] == [0, 1, 2]
    assert len({row["fight_id"] for row in rows}) == 1
    assert len({row["episode_id"] for row in rows}) == DRAW_ORDERS_PER_FIGHT
    assert {row["source"] for row in rows} == {SOURCE_HUMAN}
    session.logger.close()


def test_defeated_draw_restarts_the_same_fight() -> None:
    manager = RunManager(seed=1, character_id="Silent", ascension_level=10, start_with_neow=False)
    manager.draw_orders_per_fight = DRAW_ORDERS_PER_FIGHT
    manager._enter_combat(RoomType.MONSTER)
    combat = manager.get_combat_state()
    assert combat is not None
    starting_hp = combat.player.current_hp
    enemies = tuple((enemy.monster_id, enemy.max_hp) for enemy in combat.enemies)
    combat.player.current_hp = 0
    combat.is_over = True
    combat.player_won = False
    result = manager._resolve_combat_end()
    assert result["phase"] == RunManager.PHASE_COMBAT
    assert manager.phase == RunManager.PHASE_COMBAT
    assert not manager.is_over
    restarted = manager.get_combat_state()
    assert restarted is not None
    assert restarted is not combat
    assert restarted.player.current_hp == starting_hp
    assert tuple((enemy.monster_id, enemy.max_hp) for enemy in restarted.enemies) == enemies
    assert manager._draw_order_index == 1
