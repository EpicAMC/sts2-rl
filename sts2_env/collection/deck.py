"""Silent decks for collected combats.

The deck is the Silent starter, Ascender's Bane at ascension 5 and above,
then extra cards from the Silent combat pool. Easy fights add 0 to 3 cards.
Hard, elite, and boss fights add 0 to 6. Rarity uses the ascension reward
table. Upgrades use :func:`sts2_env.run.rewards.roll_for_upgrade`. Duplicates
are kept. Colorless cards and other characters' cards are not added.
"""

from __future__ import annotations

from sts2_env.cards.base import CardInstance
from sts2_env.cards.factory import card_metadata, create_card, eligible_character_cards
from sts2_env.cards.silent import create_silent_starter_deck
from sts2_env.cards.status import make_ascenders_bane
from sts2_env.core.enums import CardId, CardRarity
from sts2_env.core.rng import Rng
from sts2_env.run.odds import CardRarityOdds
from sts2_env.run.rewards import (
    CARD_UPGRADE_ODD_SCALING,
    COMBAT_CARD_UPGRADE_BASE_CHANCE,
    SCARCITY_ASCENSION_LEVEL,
    SCARCITY_CARD_UPGRADE_ODD_SCALING,
    roll_for_upgrade,
)

CHARACTER_ID = "Silent"
ASCENSION_LEVEL = 10
ACT_INDEX = 0
STARTER_SIZE = 12
ASCENDERS_BANE_ASCENSION = 5

_EXTRA_CARDS = {
    "easy": (0, 3),
    "hard": (0, 6),
    "elite": (0, 6),
    "boss": (0, 6),
}
_RARITY_CONTEXT = {
    "easy": "regular",
    "hard": "regular",
    "elite": "elite",
    "boss": "boss",
}


class _ActContext:
    """The two fields :func:`roll_for_upgrade` reads off a run."""

    def __init__(self, ascension_level: int, current_act_index: int) -> None:
        self.ascension_level = ascension_level
        self.current_act_index = current_act_index


def extra_card_bounds(pool: str) -> tuple[int, int]:
    try:
        return _EXTRA_CARDS[pool]
    except KeyError as exc:
        raise ValueError(f"unknown encounter pool {pool!r}") from exc


def reward_upgrade_chance(
    rarity: CardRarity,
    *,
    ascension: int = ASCENSION_LEVEL,
    act_index: int = ACT_INDEX,
) -> float:
    """Odds :func:`roll_for_upgrade` uses for a combat reward card.

    Act 1 is index 0, so an ascension 10 card's chance is 0. A later act
    adds ``0.125`` per act for a non-rare at ascension 7 and above, and
    ``0.25`` below that. Rares stay at the base chance.
    """

    odds = COMBAT_CARD_UPGRADE_BASE_CHANCE
    if rarity != CardRarity.RARE:
        scaling = (
            SCARCITY_CARD_UPGRADE_ODD_SCALING
            if ascension >= SCARCITY_ASCENSION_LEVEL
            else CARD_UPGRADE_ODD_SCALING
        )
        odds += act_index * scaling
    return odds


def _next_rarity(rarity: CardRarity) -> CardRarity:
    if rarity == CardRarity.COMMON:
        return CardRarity.UNCOMMON
    return CardRarity.RARE


def _bucket(rarity: CardRarity) -> list[CardId]:
    return eligible_character_cards(
        CHARACTER_ID,
        rarity=rarity,
        generation_context="combat",
        is_multiplayer=False,
    )


def sample_extra_cards(
    rng: Rng,
    *,
    pool: str,
    ascension: int = ASCENSION_LEVEL,
    act_index: int = ACT_INDEX,
) -> list[CardInstance]:
    low, high = extra_card_bounds(pool)
    count = rng.next_int(low, high)
    if count == 0:
        return []
    context = _RARITY_CONTEXT[pool]
    odds = CardRarityOdds(ascension)
    act = _ActContext(ascension, act_index)
    rarities = [odds.roll(rng, context) for _ in range(count)]
    cards: list[CardInstance] = []
    for rarity in rarities:
        bucket = _bucket(rarity)
        while not bucket and rarity != CardRarity.RARE:
            rarity = _next_rarity(rarity)
            bucket = _bucket(rarity)
        if not bucket:
            raise RuntimeError(f"Silent combat pool has no {rarity} cards")
        card_id = rng.choice(bucket)
        metadata = card_metadata(card_id)
        upgraded = roll_for_upgrade(act, metadata.rarity, rng)
        cards.append(create_card(card_id, upgraded=upgraded))
    return cards


def build_silent_deck(
    rng: Rng,
    *,
    pool: str = "easy",
    ascension: int = ASCENSION_LEVEL,
    act_index: int = ACT_INDEX,
) -> list[CardInstance]:
    deck = create_silent_starter_deck()
    if ascension >= ASCENDERS_BANE_ASCENSION:
        deck.append(make_ascenders_bane())
    deck.extend(sample_extra_cards(rng, pool=pool, ascension=ascension, act_index=act_index))
    return deck


def deck_pairs(cards: list[CardInstance]) -> tuple[tuple[str, bool], ...]:
    return tuple((card.card_id.name, bool(card.upgraded)) for card in cards)
