"""Tests for the combat-only collection web session."""

import json

import sts2_env.events  # noqa: F401

from sts2_env.collection.deck import ASCENSION_LEVEL, CHARACTER_ID
from sts2_env.collection.encounters import POOL_EASY, PILOT_REGIONS
from sts2_env.run.run_manager import RunManager
from sts2_env.web.play_collect import CollectionSession, select_encounters

SESSION_SEED = 7
MAX_CLICKS = 4000


def _click_first_play_or_end_turn(state: dict) -> int:
    actions = state["actions"]
    for kind in ("play_card", "choose", "end_turn", "confirm_choice"):
        match = next((action for action in actions if action["kind"] == kind), None)
        if match is not None:
            return match["index"]
    raise AssertionError(f"no clickable combat action in {actions!r}")


def test_collection_session_starts_in_combat_with_a_pilot_deck() -> None:
    session = CollectionSession(seed=SESSION_SEED)

    state = session.start()

    assert state["phase"] == RunManager.PHASE_COMBAT
    assert state["screen"]["type"] == "combat"
    assert state["screen"]["draw_order"] == "Draw 1 of 3"
    assert state["character"] == CHARACTER_ID
    assert state["ascension"] == ASCENSION_LEVEL
    assert state["collection"]["pool"] == POOL_EASY
    assert state["collection"]["region"] in PILOT_REGIONS
    assert state["screen"]["player"]["hp"] == "70/70"
    assert "Ascenders Bane" in " ".join(state["inventory"]["deck"])


def test_collection_session_is_deterministic_for_a_sampler_seed() -> None:
    first = CollectionSession(seed=SESSION_SEED).start()
    second = CollectionSession(seed=SESSION_SEED).start()

    assert first["collection"] == second["collection"]
    assert first["inventory"]["deck"] == second["inventory"]["deck"]
    assert first["screen"]["hand"] == second["screen"]["hand"]


def test_collection_session_rolls_into_the_next_fight_and_logs_three_draws(tmp_path) -> None:
    path = tmp_path / "human.jsonl"
    session = CollectionSession(record_path=path, seed=SESSION_SEED)
    state = session.start()
    first_encounter = state["collection"]["encounter"]

    clicks = 0
    while state["collection"]["fights_completed"] == 0 and clicks < MAX_CLICKS:
        state = session.take_action(_click_first_play_or_end_turn(state))
        clicks += 1

    assert state["collection"]["fights_completed"] == 1
    assert state["phase"] == RunManager.PHASE_COMBAT
    assert state["screen"]["type"] == "combat"
    assert state["screen"]["draw_order"] == "Draw 1 of 3"
    assert state["last_description"].endswith(f"New fight: {state['collection']['encounter']}.")
    assert first_encounter in state["last_description"]

    session.logger.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summaries = [row for row in rows if row.get("schema") == "combat_summary"]
    assert len(summaries) == 3
    assert {row["draw_index"] for row in summaries} == {0, 1, 2}
    assert len({row["fight_id"] for row in summaries}) == 1
    assert len({row["episode_id"] for row in summaries}) == 3
    assert all(row["encounter"] == first_encounter for row in summaries)


def test_select_encounters_filters_the_catalog() -> None:
    assert select_encounters() is None

    elites = select_encounters(pools=["elite"], regions=["overgrowth"])

    assert elites
    assert all(entry.pool == "elite" and entry.region == "overgrowth" for entry in elites)
