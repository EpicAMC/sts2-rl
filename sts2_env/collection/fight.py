"""Build a pilot combat and play it through :class:`CombatLogger`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from sts2_env.agents.adapters import apply, decision_from_combat
from sts2_env.agents.protocol import CombatAgent
from sts2_env.cards.base import CardInstance, reset_instance_counter
from sts2_env.cards.factory import create_card
from sts2_env.characters.all import get_character
from sts2_env.collection.deck import (
    ACT_INDEX,
    ASCENSION_LEVEL,
    CHARACTER_ID,
    build_silent_deck,
    deck_pairs,
)
from sts2_env.collection.encounters import CombatEncounter, sample_encounter
from sts2_env.collection.log import CombatLogger, CombatSummary, new_episode_id
from sts2_env.core.combat import CombatState
from sts2_env.core.enums import CardId
from sts2_env.core.rng import INT_MAX, Rng

_DEFAULT_MAX_DECISIONS = 10_000
DRAW_ORDERS_PER_FIGHT = 3


@dataclass(frozen=True, slots=True)
class BuiltCombat:
    combat: CombatState
    encounter: CombatEncounter
    deck: tuple[tuple[str, bool], ...]


@dataclass(frozen=True, slots=True)
class PilotSetup:
    """One encounter and deck, plus a seed for each draw order."""

    encounter: CombatEncounter
    deck: tuple[tuple[str, bool], ...]
    combat_seed: int
    encounter_seed: int
    draw_seeds: tuple[int, ...]


def snapshot_deck(combat: CombatState) -> tuple[tuple[str, bool], ...]:
    """Upgrade flags for the deck the fight started with."""

    return tuple(
        (card.card_id.name, bool(card.upgraded))
        for card in combat.current_player_state.starting_deck
    )


def summary_for_combat(
    combat: CombatState,
    *,
    episode_id: str,
    source: str,
    encounter: str,
    encounter_pool: str,
    starting_hp: int,
    region: str = "",
    deck: tuple[tuple[str, bool], ...] = (),
    fight_id: str = "",
    draw_index: int = 0,
) -> CombatSummary:
    ending_hp = max(0, int(combat.player.current_hp))
    return CombatSummary(
        episode_id=episode_id,
        source=source,
        encounter=encounter,
        encounter_pool=encounter_pool,
        victory=bool(combat.player_won),
        starting_hp=starting_hp,
        ending_hp=ending_hp,
        hp_loss=starting_hp - ending_hp,
        turns=int(combat.round_number),
        region=region,
        deck=deck,
        fight_id=fight_id,
        draw_index=draw_index,
    )


def _card_from_pair(type_id: str, upgraded: bool) -> CardInstance:
    return create_card(CardId[type_id], upgraded=upgraded)


def _silent_combat(cards: list[CardInstance], rng_seed: int) -> CombatState:
    character = get_character(CHARACTER_ID)
    gold = character.starting_gold
    if ASCENSION_LEVEL >= 3:
        gold = round(gold * 0.75)
    max_potion_slots = 2 if ASCENSION_LEVEL >= 4 else 3
    return CombatState(
        player_hp=character.starting_hp,
        player_max_hp=character.starting_hp,
        deck=cards,
        rng_seed=rng_seed,
        relics=[character.starting_relic],
        gold=gold,
        character_id=CHARACTER_ID,
        max_potion_slots=max_potion_slots,
        ascension_level=ASCENSION_LEVEL,
    )


def build_pilot_combat(
    rng: Rng,
    encounter: CombatEncounter | None = None,
    encounters: Sequence[CombatEncounter] | None = None,
) -> BuiltCombat:
    """Silent, ascension 10, one easy fight from the pilot pools.

    ``encounters`` replaces the pilot list when a later pool is added.
    The deck rule still follows that encounter's pool name.
    """

    reset_instance_counter()
    chosen = encounter if encounter is not None else sample_encounter(rng, encounters)
    cards = build_silent_deck(rng, pool=chosen.pool, ascension=ASCENSION_LEVEL, act_index=ACT_INDEX)
    pairs = deck_pairs(cards)
    combat = _silent_combat(cards, rng.next_int(0, INT_MAX))
    chosen.setup(combat, Rng(rng.next_int(0, INT_MAX)))
    combat.start_combat()
    return BuiltCombat(combat=combat, encounter=chosen, deck=pairs)


def sample_pilot_setup(
    rng: Rng,
    encounters: Sequence[CombatEncounter] | None = None,
    *,
    draw_orders: int = DRAW_ORDERS_PER_FIGHT,
) -> PilotSetup:
    """Sample one encounter and deck, then a seed for each draw order."""

    if draw_orders < 1:
        raise ValueError("draw_orders must be at least 1")
    chosen = sample_encounter(rng, encounters)
    cards = build_silent_deck(rng, pool=chosen.pool, ascension=ASCENSION_LEVEL, act_index=ACT_INDEX)
    return PilotSetup(
        encounter=chosen,
        deck=deck_pairs(cards),
        combat_seed=rng.next_int(0, INT_MAX),
        encounter_seed=rng.next_int(0, INT_MAX),
        draw_seeds=tuple(rng.next_int(0, INT_MAX) for _ in range(draw_orders)),
    )


def start_pilot_draw(setup: PilotSetup, draw_seed: int) -> CombatState:
    """Start ``setup`` with one shuffle seed.

    Enemy setup uses ``setup.encounter_seed``. The shuffle stream uses
    ``draw_seed``, so the draw order changes and the encounter does not.
    """

    reset_instance_counter()
    cards = [_card_from_pair(type_id, upgraded) for type_id, upgraded in setup.deck]
    combat = _silent_combat(cards, setup.combat_seed)
    setup.encounter.setup(combat, Rng(setup.encounter_seed))
    draw_rng = Rng(draw_seed)
    combat.rng.shuffle = draw_rng.shuffle  # type: ignore[method-assign]
    combat.start_combat()
    return combat


def play_logged_combat(
    combat: CombatState,
    agent: CombatAgent,
    logger: CombatLogger,
    *,
    episode_id: str | None = None,
    encounter: str,
    encounter_pool: str,
    region: str = "",
    deck: tuple[tuple[str, bool], ...] = (),
    fight_id: str = "",
    draw_index: int = 0,
    player_id: int | None = None,
    max_decisions: int = _DEFAULT_MAX_DECISIONS,
) -> CombatSummary:
    """Play one fight and append its decisions and summary on ``logger``."""

    if episode_id is None:
        episode_id = new_episode_id()
    logger.begin_episode(episode_id)
    starting_hp = int(combat.player.current_hp)
    index = 0
    while index < max_decisions:
        decision = decision_from_combat(combat, episode_id=episode_id, player_id=player_id)
        if combat.is_over or not decision.legal_actions:
            break
        chosen = agent.act(decision)
        if not apply(combat, chosen, player_id=player_id):
            raise ValueError(f"combat agent returned an illegal action: {chosen!r}")
        logger.record_decision(decision, chosen)
        index += 1
    else:
        decision = decision_from_combat(combat, episode_id=episode_id, player_id=player_id)
        if not (combat.is_over or not decision.legal_actions):
            raise RuntimeError(
                f"logged combat stopped after {max_decisions} decisions and the fight is still open"
            )
    summary = summary_for_combat(
        combat,
        episode_id=episode_id,
        source=logger.source,
        encounter=encounter,
        encounter_pool=encounter_pool,
        starting_hp=starting_hp,
        region=region,
        deck=deck,
        fight_id=fight_id,
        draw_index=draw_index,
    )
    logger.record_combat_summary(summary)
    return summary


def collect_episodes(
    agent: CombatAgent,
    *,
    source: str,
    episodes: int,
    path: str | Path | None,
    seed: int,
    encounters: Sequence[CombatEncounter] | None = None,
    max_decisions: int = _DEFAULT_MAX_DECISIONS,
) -> list[CombatSummary]:
    """Generate ``episodes`` pilot fights and log each draw order under ``source``.

    One episode is one encounter and deck. Each of the
    ``DRAW_ORDERS_PER_FIGHT`` shuffle seeds is its own logged combat.
    """

    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    rng = Rng(seed)
    logger = CombatLogger(path, source=source)
    summaries: list[CombatSummary] = []
    try:
        for _ in range(episodes):
            setup = sample_pilot_setup(rng, encounters)
            fight_id = new_episode_id()
            for draw_index, draw_seed in enumerate(setup.draw_seeds):
                combat = start_pilot_draw(setup, draw_seed)
                summaries.append(
                    play_logged_combat(
                        combat,
                        agent,
                        logger,
                        episode_id=new_episode_id(),
                        encounter=setup.encounter.name,
                        encounter_pool=setup.encounter.pool,
                        region=setup.encounter.region,
                        deck=setup.deck,
                        fight_id=fight_id,
                        draw_index=draw_index,
                        max_decisions=max_decisions,
                    )
                )
    finally:
        logger.close()
    return summaries
