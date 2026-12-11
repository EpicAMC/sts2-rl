"""Shared scoring for the one-step block and damage heuristics.

Both hosts hand the agent a ``CombatDecision``. Incoming attack numbers are
read off that view. A simulator intent stores the move's base damage, so
strength, weak, and vulnerable are applied here. A bridge intent stores the
damage the live client already computed, so those powers are not applied a
second time. A hypothetical debuff inverts that reported hit and recomputes it.

This is a greedy estimate. It does not roll out past the current turn, and
it does not value cards a generated card would itself create.

A power is still given a block and a damage number. One that pays off when
cards are played is worth half the extra block or damage the other cards in
hand, the draw pile, and the discard pile would gain. One that pays off each
turn is worth its block or damage times the turns left in the fight. Those
turns are the living enemies' remaining HP divided by the HP already removed
per round. The average so far is treated as the average still to come. Before
any HP is removed, that average is the damage of the cards in the deck,
counted as one round. When that is also zero, one turn is left.

One exception runs before that greedy choice. A bounded search of the
plays and potions still available asks whether this turn can drop every
enemy to 0 HP. When such a line exists, its first action is played. A
kill that leaves the fight going still counts: the attack that enemy
will not play is defensive value. A play that names an enemy is aimed at
the lowest current HP.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from functools import lru_cache

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    SkipSelection,
    UsePotion,
)
from sts2_env.agents.decision import CombatDecision, LegalAction
from sts2_env.agents.view import CardView, CombatView, CreatureView, PotionView
from sts2_env.core.constants import FRAIL_MULTIPLIER, VULNERABLE_MULTIPLIER, WEAK_MULTIPLIER

_ATTACK_INTENTS = frozenset({"ATTACK", "MULTI_ATTACK"})
_RANDOM_ATTACK_DAMAGE = 6
_WEAK_KEYS = ("weak", "sapping_weak")
_STRENGTH_LOSS_KEYS = ("strength_loss",)
_POISON_KEYS = ("poison", "poison_power")
_POWER_IS_WEAK = frozenset({"SHOCKWAVE", "UPPERCUT"})
_FIXED_HITS = {"TWIN_STRIKE": 2, "DAGGER_SPRAY": 2}
_GENERATED = {
    # type id, effect-var key, default count, copy the parent's upgrade
    "BLADE_DANCE": ("SHIV", "cards", 3, False),
    "CLOAK_AND_DAGGER": ("SHIV", "cards", 1, False),
    "LEADING_STRIKE": ("SHIV", "shivs", 2, False),
    "UP_MY_SLEEVE": ("SHIV", "cards", 3, False),
    "FAN_OF_KNIVES_CARD": ("SHIV", "shivs", 2, False),
    "HIDDEN_DAGGERS": ("SHIV", "shivs", 2, True),
    "INFERNAL_BLADE": ("", None, 1, False),
    "DISCOVERY": ("", None, 1, False),
}


@dataclass(frozen=True, slots=True)
class ActionScore:
    """One legal play or potion, scored from the current view."""

    action: CombatAction
    index: int
    energy_cost: int
    effective_block: float
    total_defensive_value: float
    expected_damage: float
    block_efficiency: float
    damage_efficiency: float


@dataclass(frozen=True, slots=True)
class _Generated:
    type_id: str
    count: int
    upgraded: bool


@dataclass(frozen=True, slots=True)
class _Profile:
    damage: int = 0
    block: int = 0
    weak: int = 0
    strength_loss: int = 0
    poison: int = 0
    hits: int = 1
    target: str = ""
    generated: tuple[_Generated, ...] = ()


@dataclass(frozen=True, slots=True)
class _PotionProfile:
    damage: int = 0
    block: int = 0
    weak: int = 0
    strength_loss: int = 0
    poison: int = 0
    all_enemies: bool = False
    unpowered: bool = False


@dataclass(frozen=True, slots=True)
class _Adjust:
    strength_delta: int = 0
    apply_weak: bool = False


_LETHAL_DEPTH = 16
_LETHAL_NODES = 4000


class _LethalBudget(Exception):
    """The turn-lethal search looked at too many boards."""


_POTIONS = {
    "BLOCKPOTION": _PotionProfile(block=12, unpowered=True),
    "FIREPOTION": _PotionProfile(damage=20, unpowered=True),
    "EXPLOSIVEAMPOULE": _PotionProfile(damage=10, all_enemies=True, unpowered=True),
    "WEAKPOTION": _PotionProfile(weak=3),
    "POISONPOTION": _PotionProfile(poison=6),
    "SHACKLINGPOTION": _PotionProfile(strength_loss=7, all_enemies=True),
    "SHIPINABOTTLE": _PotionProfile(block=10, unpowered=True),
}


def validate_randomness_coefficient(value: float) -> float:
    """Return ``value`` when it is between 0 and 1 inclusive."""

    try:
        coefficient = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("randomness_coefficient must be between 0 and 1") from exc
    if coefficient != coefficient or not 0.0 <= coefficient <= 1.0:
        raise ValueError("randomness_coefficient must be between 0 and 1")
    return coefficient


def efficiency(value: float, energy_cost: int) -> float:
    """Value per energy. A zero-cost or negative-cost action keeps ``value``."""

    if energy_cost <= 0:
        return value
    return value / energy_cost


def power_amount(creature: CreatureView, name: str) -> int:
    wanted = name.upper()
    return sum(amount for raw, amount in creature.powers if raw.upper() == wanted)


def unblocked_incoming(state: CombatView) -> int:
    """HP the current enemy attacks would remove after the player's block."""

    return _unblocked(_incoming_hits(state, {}), state.player.block)


def evaluate_decision(decision: CombatDecision) -> tuple[ActionScore, ...]:
    """Score every legal card play and potion. Menus and end turn are omitted."""

    scores: list[ActionScore] = []
    for index, row in enumerate(decision.legal_actions):
        action = row.action
        if isinstance(action, PlayCard):
            card = _find_card(decision.state.hand, action.card_ref)
            if card is None:
                continue
            scores.append(_score_card(decision.state, card, action, row, index))
        elif isinstance(action, UsePotion):
            potion = _find_potion(decision.state.potions, action.potion_ref)
            if potion is None:
                continue
            scores.append(_score_potion(decision.state, potion, action, row, index))
    return tuple(scores)


def select_overblock(decision: CombatDecision) -> CombatAction:
    """Play efficient block, then damage, then block that finishes the hit.

    The comparison uses the single best defensive action. When that action's
    prevented damage is at most half of its defensive output, it stays unplayed
    while a damaging play remains. Once no play or potion deals damage, block
    is played until the current attacks would remove no HP, including a play
    that blocks more than the remaining hit.
    """

    _require_legal(decision)
    if decision.state.choice is not None:
        return _select_menu(decision)
    lethal = _lethal_action(decision)
    if lethal is not None:
        return lethal
    scores = evaluate_decision(decision)
    defensive = [
        score
        for score in _focus_lowest_hp(decision.state, scores)
        if score.total_defensive_value > 0
    ]
    if defensive:
        best = max(defensive, key=lambda score: (score.block_efficiency, -score.index))
        if best.effective_block > 0.5 * best.total_defensive_value:
            return best.action
    offense = _select_offense_or_end(decision, scores)
    if not isinstance(offense, EndTurn):
        return offense
    if unblocked_incoming(decision.state) > 0:
        finishing = [
            score
            for score in _focus_lowest_hp(decision.state, scores)
            if score.effective_block > 0
        ]
        if finishing:
            best = max(finishing, key=lambda score: (score.block_efficiency, -score.index))
            return best.action
    return offense


def select_underblock(decision: CombatDecision) -> CombatAction:
    """Spend the best block-efficiency action that still prevents damage.

    A block card prevents nothing once the current hit is covered. A power
    keeps the block estimated for the rest of the deck or the fight, so it
    is still played after that hit is covered.
    """

    _require_legal(decision)
    if decision.state.choice is not None:
        return _select_menu(decision)
    lethal = _lethal_action(decision)
    if lethal is not None:
        return lethal
    scores = evaluate_decision(decision)
    defensive = [
        score
        for score in _focus_lowest_hp(decision.state, scores)
        if score.effective_block > 0
    ]
    if defensive:
        best = max(defensive, key=lambda score: (score.block_efficiency, -score.index))
        return best.action
    return _select_offense_or_end(decision, scores)


def apply_random_replacement(
    chosen: CombatAction,
    decision: CombatDecision,
    coefficient: float,
    rng: random.Random,
) -> CombatAction:
    """Replace ``chosen`` with a uniform legal action with probability ``coefficient``.

    A coefficient of 0 does not draw from ``rng``. A coefficient of 1 always
    replaces. End Turn is eligible when the host listed it.
    """

    if coefficient <= 0.0 or not decision.legal_actions:
        return chosen
    if coefficient < 1.0 and rng.random() >= coefficient:
        return chosen
    return rng.choice([row.action for row in decision.legal_actions])


def _select_offense_or_end(
    decision: CombatDecision,
    scores: tuple[ActionScore, ...] | list[ActionScore],
) -> CombatAction:
    pool = _focus_lowest_hp(decision.state, scores)
    offensive = [score for score in pool if score.expected_damage > 0]
    if not offensive:
        offensive = [score for score in scores if score.expected_damage > 0]
    if offensive:
        best = max(offensive, key=lambda score: (score.damage_efficiency, -score.index))
        return best.action
    return _end_or_first(decision)


def _focus_lowest_hp(
    state: CombatView,
    scores: tuple[ActionScore, ...] | list[ActionScore],
) -> list[ActionScore]:
    """Keep untargeted plays and plays aimed at the lowest-HP enemy."""

    lowest = _lowest_living_hp(state)
    if lowest is None:
        return list(scores)
    focused = [
        score
        for score in scores
        if (hp := _single_target_hp(state, score.action)) is None or hp == lowest
    ]
    return focused or list(scores)


def _lowest_living_hp(state: CombatView) -> int | None:
    creature = _lowest_hp_creature(_living(state))
    return None if creature is None else creature.hp


def _lowest_hp_creature(creatures: tuple[CreatureView, ...]) -> CreatureView | None:
    if not creatures:
        return None
    return min(creatures, key=lambda creature: (creature.hp, creature.ref))


def _single_target_hp(state: CombatView, action: CombatAction) -> int | None:
    ref = getattr(action, "target_ref", None)
    if not ref:
        return None
    for enemy in state.enemies:
        if enemy.ref == ref and enemy.is_alive:
            return enemy.hp
    return None


@dataclass(frozen=True, slots=True)
class _Board:
    energy: int
    hand: tuple[CardView, ...]
    potions: tuple[PotionView, ...]
    enemies: tuple[CreatureView, ...]


class _NodeBudget:
    def __init__(self) -> None:
        self.left = _LETHAL_NODES

    def tick(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise _LethalBudget


def _lethal_action(decision: CombatDecision) -> CombatAction | None:
    """First step of a line that leaves every enemy at 0 HP, if one exists.

    The line is priced with the same hit, poison, and created-card numbers
    as the one-step scores. A random hit is used only when one enemy is
    left, so the kill does not depend on which enemy it lands on. The
    search prefers a first step aimed at the lowest-HP enemy.
    """

    state = decision.state
    enemies = tuple(enemy for enemy in state.enemies if enemy.is_alive and enemy.hp > 0)
    if not enemies:
        return None
    playable = {
        row.action.card_ref
        for row in decision.legal_actions
        if isinstance(row.action, PlayCard)
    }
    usable = {
        row.action.potion_ref
        for row in decision.legal_actions
        if isinstance(row.action, UsePotion)
    }
    hand = tuple(card for card in state.hand if card.ref in playable)
    potions = tuple(potion for potion in state.potions if potion.ref in usable)
    energy = state.energy if state.energy is not None else 0
    starts = [
        (index, row)
        for index, row in enumerate(decision.legal_actions)
        if isinstance(row.action, (PlayCard, UsePotion))
    ]
    starts.sort(key=lambda item: _lethal_start_key(state, item[1].action, item[0]))
    budget = _NodeBudget()
    memo: dict[tuple[object, ...], bool] = {}
    try:
        for _index, row in starts:
            if not _opens_with_damage(state, hand, potions, row):
                continue
            board = _board_after_row(state, hand, potions, enemies, energy, row)
            if board is None:
                continue
            if _all_dead(board.enemies):
                return row.action
            if state.energy is None:
                continue
            if _board_can_finish(board, state.player, budget, memo, depth=1):
                return row.action
    except _LethalBudget:
        return None
    return None


def _opens_with_damage(
    state: CombatView,
    hand: tuple[CardView, ...],
    potions: tuple[PotionView, ...],
    row: LegalAction,
) -> bool:
    """A lethal line starts with a hit, poison, or a card that creates either."""

    action = row.action
    if isinstance(action, PlayCard):
        card = _find_card(hand, action.card_ref) or _find_card(state.hand, action.card_ref)
        return card is not None and _worth_playing(card)
    if isinstance(action, UsePotion):
        potion = _find_potion(potions, action.potion_ref) or _find_potion(state.potions, action.potion_ref)
        if potion is None:
            return False
        profile = _POTIONS.get(_compact(potion.potion_id), _PotionProfile())
        return profile.damage > 0 or profile.poison > 0
    return False


def _lethal_start_key(state: CombatView, action: CombatAction, index: int) -> tuple[int, int, int]:
    hp = _single_target_hp(state, action)
    lowest = _lowest_living_hp(state)
    if hp is not None and lowest is not None and hp == lowest:
        rank = 0
    elif hp is None:
        rank = 1
    else:
        rank = 2
    return (rank, 0 if hp is None else hp, index)


def _board_after_row(
    state: CombatView,
    hand: tuple[CardView, ...],
    potions: tuple[PotionView, ...],
    enemies: tuple[CreatureView, ...],
    energy: int,
    row: LegalAction,
) -> _Board | None:
    action = row.action
    board = _Board(energy=energy, hand=hand, potions=potions, enemies=enemies)
    if isinstance(action, PlayCard):
        card = _find_card(hand, action.card_ref) or _find_card(state.hand, action.card_ref)
        if card is None:
            return None
        cost = row.energy_cost if row.energy_cost is not None else _nonnegative_cost(card)
        if cost is None:
            cost = 0
        mode, target_ref = _opening_mode(card, action.target_ref, enemies)
        return _play_card_board(state.player, board, card, mode, target_ref, cost)
    if isinstance(action, UsePotion):
        potion = _find_potion(potions, action.potion_ref) or _find_potion(state.potions, action.potion_ref)
        if potion is None:
            return None
        return _play_potion_board(state.player, board, potion, action.target_ref)
    return None


def _opening_mode(
    card: CardView,
    target_ref: str | None,
    enemies: tuple[CreatureView, ...],
) -> tuple[str, str | None]:
    mode, targets = _target_mode(_card_target_name(card), target_ref, enemies)
    if mode == "one":
        return "one", target_ref
    if mode == "all":
        return "all", None
    if mode == "average" and len(targets) == 1:
        return "one", targets[0].ref
    return "none", None


def _board_can_finish(
    board: _Board,
    player: CreatureView,
    budget: _NodeBudget,
    memo: dict[tuple[object, ...], bool],
    depth: int,
) -> bool:
    if _all_dead(board.enemies):
        return True
    if depth > _LETHAL_DEPTH:
        return False
    budget.tick()
    key = (
        depth,
        board.energy,
        tuple(sorted(card.ref for card in board.hand)),
        tuple(sorted(potion.ref for potion in board.potions)),
        tuple((enemy.ref, enemy.hp, enemy.block) for enemy in board.enemies),
    )
    cached = memo.get(key)
    if cached is not None:
        return cached
    found = False
    for nxt in _next_boards(player, board):
        if _board_can_finish(nxt, player, budget, memo, depth + 1):
            found = True
            break
    memo[key] = found
    return found


def _next_boards(player: CreatureView, board: _Board) -> list[_Board]:
    boards: list[_Board] = []
    for card in board.hand:
        cost = _nonnegative_cost(card)
        if cost is None or cost > board.energy or not _worth_playing(card):
            continue
        for mode, target_ref in _commitments(card, board.enemies):
            boards.append(_play_card_board(player, board, card, mode, target_ref, cost))
    for potion in board.potions:
        boards.extend(_potion_boards(player, board, potion))
    return boards


def _commitments(
    card: CardView,
    enemies: tuple[CreatureView, ...],
) -> tuple[tuple[str, str | None], ...]:
    living = sorted(
        (enemy for enemy in enemies if enemy.is_alive and enemy.hp > 0),
        key=lambda enemy: (enemy.hp, enemy.ref),
    )
    kind = _card_target_name(card).upper()
    if kind == "ALL_ENEMIES":
        return (("all", None),)
    if kind == "RANDOM_ENEMY":
        if len(living) == 1:
            return (("one", living[0].ref),)
        if _will_generate(card):
            return (("none", None),)
        return ()
    if kind in {"ANY_ENEMY", ""}:
        if not living:
            return (("none", None),) if _will_generate(card) else ()
        return tuple(("one", enemy.ref) for enemy in living)
    if _will_generate(card):
        return (("none", None),)
    return ()


def _play_card_board(
    player: CreatureView,
    board: _Board,
    card: CardView,
    mode: str,
    target_ref: str | None,
    cost: int,
) -> _Board:
    damage, hits, poison = _attack_numbers(card)
    if mode == "none" or (damage <= 0 and poison <= 0):
        updated = board.enemies
    else:
        updated = _damage_enemies(
            player,
            board.enemies,
            damage,
            hits,
            poison,
            mode,
            target_ref,
            unpowered=False,
        )
    kept = () if card.type_id == "STORM_OF_STEEL" else tuple(
        other for other in board.hand if other.ref != card.ref
    )
    return _Board(
        energy=max(0, board.energy - max(cost, 0)),
        hand=kept + _generated_card_views(card, board.hand),
        potions=board.potions,
        enemies=updated,
    )


def _play_potion_board(
    player: CreatureView,
    board: _Board,
    potion: PotionView,
    target_ref: str | None,
) -> _Board | None:
    profile = _POTIONS.get(_compact(potion.potion_id), _PotionProfile())
    kept = tuple(other for other in board.potions if other.ref != potion.ref)
    if profile.all_enemies:
        mode, chosen = "all", None
    elif target_ref:
        mode, chosen = "one", target_ref
    else:
        living = [enemy for enemy in board.enemies if enemy.is_alive and enemy.hp > 0]
        if len(living) != 1:
            return _Board(board.energy, board.hand, kept, board.enemies)
        mode, chosen = "one", living[0].ref
    updated = _damage_enemies(
        player,
        board.enemies,
        profile.damage,
        1,
        profile.poison,
        mode,
        chosen,
        unpowered=profile.unpowered,
    )
    return _Board(board.energy, board.hand, kept, updated)


def _potion_boards(player: CreatureView, board: _Board, potion: PotionView) -> list[_Board]:
    profile = _POTIONS.get(_compact(potion.potion_id), _PotionProfile())
    if profile.damage <= 0 and profile.poison <= 0:
        return []
    if profile.all_enemies:
        played = _play_potion_board(player, board, potion, None)
        return [] if played is None else [played]
    living = sorted(
        (enemy for enemy in board.enemies if enemy.is_alive and enemy.hp > 0),
        key=lambda enemy: (enemy.hp, enemy.ref),
    )
    return [
        played
        for enemy in living
        if (played := _play_potion_board(player, board, potion, enemy.ref)) is not None
    ]


def _generated_card_views(card: CardView, hand: tuple[CardView, ...]) -> tuple[CardView, ...]:
    if card.type_id == "STORM_OF_STEEL":
        count = sum(1 for other in hand if other.ref != card.ref)
        specs = (_Generated("SHIV", count, card.upgraded),) if count else ()
    else:
        specs = _card_profile(card.type_id, card.upgraded).generated
    views: list[CardView] = []
    serial = 0
    for spec in specs:
        if spec.count <= 0:
            continue
        if spec.type_id == "":
            for _ in range(spec.count):
                views.append(
                    CardView(
                        ref=f"gen:{card.ref}:random:{serial}",
                        type_id="RANDOM_ATTACK",
                        cost=0,
                        card_type="ATTACK",
                        target="ANY_ENEMY",
                        base_damage=_RANDOM_ATTACK_DAMAGE,
                    )
                )
                serial += 1
            continue
        child = _card_profile(spec.type_id, spec.upgraded)
        for _ in range(spec.count):
            views.append(
                CardView(
                    ref=f"gen:{card.ref}:{spec.type_id}:{serial}",
                    type_id=spec.type_id,
                    cost=_printed_cost(spec.type_id, spec.upgraded),
                    card_type="ATTACK",
                    target=child.target or "ANY_ENEMY",
                    upgraded=spec.upgraded,
                    base_damage=child.damage,
                    base_block=child.block,
                )
            )
            serial += 1
    return tuple(views)


def _worth_playing(card: CardView) -> bool:
    damage, _hits, poison = _attack_numbers(card)
    return damage > 0 or poison > 0 or _will_generate(card)


def _will_generate(card: CardView) -> bool:
    if card.type_id == "STORM_OF_STEEL":
        return True
    return bool(_card_profile(card.type_id, card.upgraded).generated)


def _attack_numbers(card: CardView) -> tuple[int, int, int]:
    profile = _card_profile(card.type_id, card.upgraded)
    damage = card.base_damage if card.base_damage is not None else profile.damage
    return damage, profile.hits, profile.poison


def _card_target_name(card: CardView) -> str:
    if card.target:
        return card.target
    return _card_profile(card.type_id, card.upgraded).target


def _nonnegative_cost(card: CardView) -> int | None:
    if card.cost is None or card.cost < 0:
        return None
    return card.cost


@lru_cache(maxsize=None)
def _printed_cost(type_id: str, upgraded: bool) -> int:
    template = _template_card(type_id, upgraded)
    if template is None or getattr(template, "has_energy_cost_x", False):
        return -1
    return int(template.cost)


def _all_dead(enemies: tuple[CreatureView, ...]) -> bool:
    return all(enemy.hp <= 0 or not enemy.is_alive for enemy in enemies)


def _damage_enemies(
    player: CreatureView,
    enemies: tuple[CreatureView, ...],
    damage: int,
    hits: int,
    poison: int,
    mode: str,
    target_ref: str | None,
    *,
    unpowered: bool,
) -> tuple[CreatureView, ...]:
    if mode == "none" or (damage <= 0 and poison <= 0):
        return enemies

    def hits_enemy(enemy: CreatureView) -> bool:
        if not enemy.is_alive or enemy.hp <= 0:
            return False
        if mode == "all":
            return True
        return enemy.ref == target_ref

    return tuple(
        _after_attack(player, enemy, damage, hits, poison, unpowered=unpowered)
        if hits_enemy(enemy)
        else enemy
        for enemy in enemies
    )


def _after_attack(
    player: CreatureView,
    enemy: CreatureView,
    damage: int,
    hits: int,
    poison: int,
    *,
    unpowered: bool,
) -> CreatureView:
    block = max(enemy.block, 0)
    hp = enemy.hp
    for hit in _outgoing_hits(player, enemy, damage, hits, unpowered=unpowered):
        if hit <= 0:
            continue
        absorbed = hit if hit < block else block
        block -= absorbed
        hp -= hit - absorbed
    if poison > 0 and hp > 0:
        hp -= poison if poison < hp else hp
    hp = max(hp, 0)
    return replace(enemy, hp=hp, block=block, is_alive=hp > 0)


def _score_card(
    state: CombatView,
    card: CardView,
    action: PlayCard,
    row: LegalAction,
    index: int,
) -> ActionScore:
    profile = _card_profile(card.type_id, card.upgraded)
    damage = card.base_damage if card.base_damage is not None else profile.damage
    block = card.base_block if card.base_block is not None else profile.block
    scored = _score_parts(
        state,
        action,
        index,
        _energy_cost(row, card),
        damage=damage,
        block=block,
        hits=profile.hits,
        weak=profile.weak,
        strength_loss=profile.strength_loss,
        poison=profile.poison,
        target_name=card.target or profile.target,
        target_ref=action.target_ref,
        unpowered=False,
        generated=_play_generated(card, profile, state),
    )
    bonus_damage, bonus_block = _power_bonus(state, card)
    if bonus_damage == 0 and bonus_block == 0:
        return scored
    expected = scored.expected_damage + bonus_damage
    prevented = scored.effective_block + bonus_block
    total = scored.total_defensive_value + bonus_block
    return replace(
        scored,
        effective_block=prevented,
        total_defensive_value=total,
        expected_damage=expected,
        block_efficiency=efficiency(prevented, scored.energy_cost),
        damage_efficiency=efficiency(expected, scored.energy_cost),
    )


def _power_bonus(state: CombatView, card: CardView) -> tuple[float, float]:
    """Extra damage and block a power is worth on this view.

    Card-triggered powers take half the extra value on the other cards in
    hand, the draw pile, and the discard pile. Turn-triggered powers take
    their per-turn number times the turns from ``_remaining_turns``.
    """

    if not _is_power(card):
        return (0.0, 0.0)
    effects = dict(_effect_map(card.type_id, card.upgraded))
    deck = _deck_without(state, card.ref)
    damage = 0.0
    block = 0.0
    strength = effects.get("strength", 0)
    if card.type_id != "DEMON_FORM_CARD" and strength > 0:
        damage += 0.5 * sum(_damage_hits(other) * strength for other in deck)
    dexterity = effects.get("dexterity", 0)
    if dexterity > 0:
        extra = _dex_extra(state.player, dexterity)
        block += 0.5 * sum(extra for other in deck if _block_amount(other) > 0)
    accuracy = effects.get("accuracy_power", 0)
    if accuracy > 0:
        damage += 0.5 * accuracy * sum(_shiv_count(other) for other in deck)
    afterimage = effects.get("afterimage_power", 0)
    if afterimage > 0:
        block += 0.5 * afterimage * len(deck)
    envenom = effects.get("envenom_power", 0)
    if envenom > 0:
        attacks = sum(1 for other in deck if _damage_hits(other) > 0)
        damage += 0.5 * envenom * attacks
    juggernaut = effects.get("juggernaut_power", 0)
    if juggernaut > 0:
        blockers = sum(1 for other in deck if _block_amount(other) > 0)
        damage += 0.5 * juggernaut * blockers
    if card.type_id == "FEEL_NO_PAIN_CARD":
        exhausts = sum(1 for other in deck if _has_keyword(other, "exhaust"))
        block += 0.5 * effects.get("power", 0) * exhausts

    turns = _remaining_turns(state)
    living = sum(1 for enemy in state.enemies if enemy.is_alive and enemy.hp > 0)
    if effects.get("poison_per_turn", 0) > 0 and living > 0:
        damage += effects["poison_per_turn"] * turns * living
    if effects.get("thorns_power", 0) > 0:
        damage += effects["thorns_power"] * turns
    if effects.get("focus_power", 0) > 0 and state.orbs:
        damage += effects["focus_power"] * len(state.orbs) * turns
    if card.type_id == "INFINITE_BLADES_CARD":
        damage += _card_profile("SHIV", False).damage * turns
    if card.type_id == "DEMON_FORM_CARD":
        damage += strength * turns
    return (damage, block)


def _remaining_turns(state: CombatView) -> float:
    """Turns the current damage rate needs to remove the enemies' HP.

    HP already removed, divided by the round number, is that rate. Before any
    HP is removed, the rate is the damage of the cards still in the deck,
    counted as one round. With no such damage, one turn remains.
    """

    living = [enemy for enemy in state.enemies if enemy.is_alive and enemy.hp > 0]
    living_hp = sum(enemy.hp + max(enemy.block, 0) for enemy in living)
    if living_hp <= 0:
        return 0.0
    dealt = sum(max(0, enemy.max_hp - enemy.hp) for enemy in state.enemies)
    rounds = state.round_number if state.round_number and state.round_number > 0 else 1
    if dealt > 0:
        return living_hp / (dealt / rounds)
    rate = sum(_raw_output(card) for card in _deck_without(state, ""))
    if rate <= 0:
        return 1.0
    return living_hp / rate


def _deck_without(state: CombatView, exclude_ref: str) -> tuple[CardView, ...]:
    """Hand cards other than ``exclude_ref``, then draw and discard ids."""

    cards = [card for card in state.hand if card.ref != exclude_ref]
    for type_id in (*(state.draw_ids or ()), *(state.discard_ids or ())):
        cards.append(CardView(ref="", type_id=type_id))
    return tuple(cards)


def _is_power(card: CardView) -> bool:
    kind = card.card_type or _template_card_type(card.type_id, card.upgraded)
    return kind.upper() == "POWER"


def _dex_extra(player: CreatureView, amount: int) -> int:
    if amount <= 0:
        return 0
    if power_amount(player, "FRAIL") > 0:
        return math.floor(amount * FRAIL_MULTIPLIER)
    return amount


def _raw_output(card: CardView) -> int:
    """Damage a deck card contributes to the fight's past-free rate."""

    profile = _card_profile(card.type_id, card.upgraded)
    damage = card.base_damage if card.base_damage is not None else profile.damage
    if damage <= 0:
        return max(profile.poison, 0)
    return damage * max(profile.hits, 1) + max(profile.poison, 0)


def _damage_hits(card: CardView) -> int:
    profile = _card_profile(card.type_id, card.upgraded)
    damage = card.base_damage if card.base_damage is not None else profile.damage
    if damage <= 0:
        return 0
    return max(profile.hits, 1)


def _block_amount(card: CardView) -> int:
    if card.base_block is not None:
        return max(card.base_block, 0)
    return max(_card_profile(card.type_id, card.upgraded).block, 0)


def _shiv_count(card: CardView) -> int:
    count = 1 if card.type_id == "SHIV" else 0
    for spec in _card_profile(card.type_id, card.upgraded).generated:
        if spec.type_id == "SHIV":
            count += spec.count
    return count


def _has_keyword(card: CardView, name: str) -> bool:
    if card.keywords:
        return name in {item.lower() for item in card.keywords}
    return name in _template_keywords(card.type_id, card.upgraded)


def _score_potion(
    state: CombatView,
    potion: PotionView,
    action: UsePotion,
    row: LegalAction,
    index: int,
) -> ActionScore:
    profile = _POTIONS.get(_compact(potion.potion_id), _PotionProfile())
    target_name = "ALL_ENEMIES" if profile.all_enemies else (potion.target or "")
    return _score_parts(
        state,
        action,
        index,
        _energy_cost(row, None),
        damage=profile.damage,
        block=profile.block,
        hits=1,
        weak=profile.weak,
        strength_loss=profile.strength_loss,
        poison=profile.poison,
        target_name=target_name,
        target_ref=action.target_ref,
        unpowered=profile.unpowered,
        generated=(),
    )


def _score_parts(
    state: CombatView,
    action: CombatAction,
    index: int,
    energy_cost: int,
    *,
    damage: int,
    block: int,
    hits: int,
    weak: int,
    strength_loss: int,
    poison: int,
    target_name: str,
    target_ref: str | None,
    unpowered: bool,
    generated: tuple[_Generated, ...],
) -> ActionScore:
    living = _living(state)
    mode, targets = _target_mode(target_name, target_ref, living)
    block_amount = _scaled_block(block, state.player, unpowered=unpowered)
    prevented, debuff_value = _defensive_effect(
        state,
        block_amount,
        weak,
        strength_loss,
        mode,
        targets,
        deaths=_death_groups(
            state, damage, hits, poison, mode, targets, unpowered=unpowered
        ),
    )
    generated_damage, generated_defense = _generated_value(state, generated)
    total_defense = block_amount + debuff_value + generated_defense
    expected = _expected_damage(
        state, damage, hits, poison, mode, targets, unpowered=unpowered
    )
    expected += generated_damage
    return ActionScore(
        action=action,
        index=index,
        energy_cost=energy_cost,
        effective_block=prevented,
        total_defensive_value=total_defense,
        expected_damage=expected,
        block_efficiency=efficiency(prevented, energy_cost),
        damage_efficiency=efficiency(expected, energy_cost),
    )


def _defensive_effect(
    state: CombatView,
    block_amount: int,
    weak: int,
    strength_loss: int,
    mode: str,
    targets: tuple[CreatureView, ...],
    *,
    deaths: list[frozenset[str]] | None = None,
) -> tuple[float, float]:
    """HP prevented, and attack damage removed by a kill or a debuff.

    Block itself is not part of the second number. The caller adds the full
    block gain. A killed enemy contributes the attack they will not play.
    """

    if not deaths:
        deaths = [frozenset()]
    before_hits = _incoming_hits(state, {})
    before_raw = sum(before_hits)
    before_hp = _unblocked(before_hits, state.player.block)
    debuff_groups = _debuff_groups(mode, targets, weak, strength_loss)
    if mode == "average" and len(deaths) > 1:
        pairs = [
            (debuff_groups[index] if index < len(debuff_groups) else {}, dead)
            for index, dead in enumerate(deaths)
        ]
    else:
        dead = deaths[0]
        adjustments = debuff_groups[0] if debuff_groups else {}
        pairs = [(adjustments, dead)]
    prevented: list[float] = []
    equivalent: list[float] = []
    for adjustments, dead in pairs:
        kept = {ref: adj for ref, adj in adjustments.items() if ref not in dead}
        after_hits = _incoming_hits(state, kept, dead)
        after_hp = _unblocked(after_hits, state.player.block + block_amount)
        prevented.append(max(0.0, float(before_hp - after_hp)))
        equivalent.append(max(0.0, float(before_raw - sum(after_hits))))
    return _mean(prevented), _mean(equivalent)


def _death_groups(
    state: CombatView,
    damage: int,
    hits: int,
    poison: int,
    mode: str,
    targets: tuple[CreatureView, ...],
    *,
    unpowered: bool,
) -> list[frozenset[str]]:
    if mode == "none" or not targets or (damage <= 0 and poison <= 0):
        return [frozenset()]
    if mode == "average":
        return [
            _killed_refs(state.player, (enemy,), "one", damage, hits, poison, unpowered=unpowered)
            for enemy in targets
        ]
    return [_killed_refs(state.player, targets, mode, damage, hits, poison, unpowered=unpowered)]


def _killed_refs(
    player: CreatureView,
    targets: tuple[CreatureView, ...],
    mode: str,
    damage: int,
    hits: int,
    poison: int,
    *,
    unpowered: bool,
) -> frozenset[str]:
    victims = targets if mode == "all" else targets[:1]
    return frozenset(
        enemy.ref
        for enemy in victims
        if enemy.is_alive
        and enemy.hp > 0
        and _after_attack(player, enemy, damage, hits, poison, unpowered=unpowered).hp <= 0
    )


def _expected_damage(
    state: CombatView,
    damage: int,
    hits: int,
    poison: int,
    mode: str,
    targets: tuple[CreatureView, ...],
    *,
    unpowered: bool,
) -> float:
    if mode == "none" or not targets or (damage <= 0 and poison <= 0):
        return 0.0
    amounts = [
        _damage_to_creature(state.player, enemy, damage, hits, poison, unpowered=unpowered)
        for enemy in targets
    ]
    if mode == "all":
        return float(sum(amounts))
    if mode == "average":
        return _mean([float(amount) for amount in amounts])
    return float(amounts[0])


def _generated_value(state: CombatView, generated: tuple[_Generated, ...]) -> tuple[float, float]:
    """Damage and defensive output of cards this action adds. Children stop here."""

    offense = 0.0
    defense = 0.0
    for spec in generated:
        count = spec.count
        if count <= 0:
            continue
        if spec.type_id == "":
            offense += count * _best_target_damage(state, _RANDOM_ATTACK_DAMAGE, 1, 0, unpowered=False)
            continue
        profile = _card_profile(spec.type_id, spec.upgraded)
        offense += count * _best_target_damage(
            state, profile.damage, profile.hits, profile.poison, unpowered=False
        )
        defense += count * _scaled_block(profile.block, state.player, unpowered=False)
        if profile.weak or profile.strength_loss:
            _, debuff_value = _defensive_effect(
                state,
                0,
                profile.weak,
                profile.strength_loss,
                "all" if profile.target.upper() == "ALL_ENEMIES" else "one",
                _debuff_targets(state, profile),
            )
            defense += debuff_value
    return offense, defense


def _best_target_damage(
    state: CombatView,
    damage: int,
    hits: int,
    poison: int,
    *,
    unpowered: bool,
) -> float:
    """Damage the action would deal to the lowest-HP living enemy."""

    living = _living(state)
    if not living or (damage <= 0 and poison <= 0):
        return 0.0
    lowest = min(enemy.hp for enemy in living)
    pool = [enemy for enemy in living if enemy.hp == lowest]
    return float(
        max(
            _damage_to_creature(state.player, enemy, damage, hits, poison, unpowered=unpowered)
            for enemy in pool
        )
    )


def _debuff_targets(state: CombatView, profile: _Profile) -> tuple[CreatureView, ...]:
    living = _living(state)
    if profile.target.upper() == "ALL_ENEMIES":
        return living
    primary = _lowest_hp_creature(living)
    return (primary,) if primary is not None else ()


def _damage_to_creature(
    attacker: CreatureView,
    target: CreatureView,
    damage: int,
    hits: int,
    poison: int,
    *,
    unpowered: bool,
) -> int:
    hit_list = _outgoing_hits(attacker, target, damage, hits, unpowered=unpowered)
    dealt = _absorbed(hit_list, target.hp, target.block)
    if poison <= 0:
        return dealt
    remaining = _hp_after(hit_list, target.hp, target.block)
    return dealt + min(poison, remaining)


def _outgoing_hits(
    attacker: CreatureView,
    target: CreatureView,
    damage: int,
    hits: int,
    *,
    unpowered: bool,
) -> list[int]:
    if damage <= 0 or hits <= 0:
        return []
    if unpowered:
        amount = damage
    else:
        amount = max(
            0,
            math.floor(
                (damage + power_amount(attacker, "STRENGTH"))
                * _multiplier(
                    power_amount(attacker, "WEAK") > 0,
                    power_amount(target, "VULNERABLE") > 0,
                )
            ),
        )
    return [amount] * hits


def _incoming_hits(
    state: CombatView,
    adjustments: dict[str, _Adjust],
    dead: frozenset[str] = frozenset(),
) -> list[int]:
    hits: list[int] = []
    for enemy in state.enemies:
        if not enemy.is_alive or enemy.ref in dead:
            continue
        adjust = adjustments.get(enemy.ref, _Adjust())
        hits.extend(
            _enemy_hits(
                enemy,
                state.player,
                state.source,
                strength_delta=adjust.strength_delta,
                apply_weak=adjust.apply_weak,
            )
        )
    return hits


def _enemy_hits(
    enemy: CreatureView,
    player: CreatureView,
    source: str,
    *,
    strength_delta: int,
    apply_weak: bool,
) -> list[int]:
    weak_now = power_amount(enemy, "WEAK") > 0
    vulnerable = power_amount(player, "VULNERABLE") > 0
    weak = True if apply_weak else weak_now
    changed = strength_delta != 0 or weak != weak_now
    reported = _reported_hits(enemy)
    if source == "bridge" and not changed:
        return reported
    powered = _powered_amounts(enemy, source, weak_now, vulnerable)
    multiplier = _multiplier(weak, vulnerable)
    return [max(0, math.floor((amount + strength_delta) * multiplier)) for amount in powered]


def _reported_hits(enemy: CreatureView) -> list[int]:
    hits: list[int] = []
    for intent in enemy.intents:
        if intent.intent.upper() not in _ATTACK_INTENTS or intent.damage is None:
            continue
        count = intent.hits if intent.hits is not None and intent.hits > 0 else 1
        hits.extend([max(0, intent.damage)] * count)
    return hits


def _powered_amounts(
    enemy: CreatureView,
    source: str,
    weak: bool,
    vulnerable: bool,
) -> list[float]:
    """Pre-multiplier attack amounts, one entry per hit.

    Simulator intents are base damage, so the enemy's strength is added.
    Bridge intents are already modified, so the current multiplier is divided
    back out before a hypothetical change is applied.
    """

    strength = power_amount(enemy, "STRENGTH")
    multiplier = _multiplier(weak, vulnerable)
    amounts: list[float] = []
    for intent in enemy.intents:
        if intent.intent.upper() not in _ATTACK_INTENTS or intent.damage is None:
            continue
        count = intent.hits if intent.hits is not None and intent.hits > 0 else 1
        if source == "bridge":
            implied = 0.0 if multiplier == 0 else intent.damage / multiplier
        else:
            implied = float(intent.damage + strength)
        amounts.extend([implied] * count)
    return amounts


def _multiplier(weak: bool, vulnerable: bool) -> float:
    multiplier = 1.0
    if weak:
        multiplier *= WEAK_MULTIPLIER
    if vulnerable:
        multiplier *= VULNERABLE_MULTIPLIER
    return multiplier


def _scaled_block(base: int, player: CreatureView, *, unpowered: bool) -> int:
    if base <= 0:
        return 0
    if unpowered:
        return base
    amount = base + power_amount(player, "DEXTERITY")
    if power_amount(player, "FRAIL") > 0:
        amount = math.floor(amount * FRAIL_MULTIPLIER)
    return max(0, amount)


def _debuff_groups(
    mode: str,
    targets: tuple[CreatureView, ...],
    weak: int,
    strength_loss: int,
) -> list[dict[str, _Adjust]]:
    if weak <= 0 and strength_loss <= 0:
        return []
    if mode == "average":
        return [_one_adjust(enemy, weak, strength_loss) for enemy in targets] or []
    if mode == "none":
        return []
    combined: dict[str, _Adjust] = {}
    for enemy in targets:
        combined.update(_one_adjust(enemy, weak, strength_loss))
    return [combined]


def _one_adjust(enemy: CreatureView, weak: int, strength_loss: int) -> dict[str, _Adjust]:
    if power_amount(enemy, "ARTIFACT") > 0:
        return {}
    return {
        enemy.ref: _Adjust(
            strength_delta=-strength_loss if strength_loss > 0 else 0,
            apply_weak=weak > 0,
        )
    }


def _target_mode(
    target_name: str,
    target_ref: str | None,
    living: tuple[CreatureView, ...],
) -> tuple[str, tuple[CreatureView, ...]]:
    kind = target_name.upper()
    if kind == "ALL_ENEMIES":
        return "all", living
    if kind == "RANDOM_ENEMY":
        return "average", living
    if target_ref:
        return "one", tuple(enemy for enemy in living if enemy.ref == target_ref)
    if kind == "ANY_ENEMY":
        return "average", living
    return "none", ()


def _play_generated(card: CardView, profile: _Profile, state: CombatView) -> tuple[_Generated, ...]:
    if card.type_id == "STORM_OF_STEEL":
        count = len(state.hand)
        if count <= 0:
            return ()
        return (_Generated("SHIV", count, card.upgraded),)
    return profile.generated


@lru_cache(maxsize=None)
def _card_profile(type_id: str, upgraded: bool) -> _Profile:
    template = _template_card(type_id, upgraded)
    if template is None:
        return _Profile(hits=_FIXED_HITS.get(type_id, 1))
    effect_vars = {str(key): int(value) for key, value in template.effect_vars.items()}
    damage = int(template.base_damage or 0)
    weak = _first_present(effect_vars, _WEAK_KEYS)
    if type_id in _POWER_IS_WEAK:
        weak += int(effect_vars.get("power", 0))
    poison = _first_present(effect_vars, _POISON_KEYS)
    hits = _FIXED_HITS.get(type_id, 1)
    repeat = effect_vars.get("repeat")
    if repeat and damage > 0:
        hits = repeat
    elif repeat and poison > 0:
        poison *= repeat
    return _Profile(
        damage=damage,
        block=int(template.base_block or 0),
        weak=weak,
        strength_loss=_first_present(effect_vars, _STRENGTH_LOSS_KEYS),
        poison=poison,
        hits=hits,
        target=getattr(template.target_type, "name", str(template.target_type)),
        generated=_generated_specs(type_id, upgraded, effect_vars),
    )


def _generated_specs(type_id: str, upgraded: bool, effect_vars: dict[str, int]) -> tuple[_Generated, ...]:
    row = _GENERATED.get(type_id)
    if row is None:
        return ()
    generated_id, key, default, match_upgrade = row
    count = effect_vars.get(key, default) if key else default
    if count <= 0:
        return ()
    return (_Generated(generated_id, count, upgraded if match_upgrade else False),)


@lru_cache(maxsize=None)
def _template_card_type(type_id: str, upgraded: bool) -> str:
    template = _template_card(type_id, upgraded)
    if template is None:
        return ""
    return getattr(template.card_type, "name", str(template.card_type))


@lru_cache(maxsize=None)
def _template_keywords(type_id: str, upgraded: bool) -> frozenset[str]:
    template = _template_card(type_id, upgraded)
    if template is None:
        return frozenset()
    return frozenset(str(keyword).lower() for keyword in template.keywords)


@lru_cache(maxsize=None)
def _effect_map(type_id: str, upgraded: bool) -> tuple[tuple[str, int], ...]:
    template = _template_card(type_id, upgraded)
    if template is None:
        return ()
    pairs: list[tuple[str, int]] = []
    for key, value in template.effect_vars.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        pairs.append((str(key), int(value)))
    return tuple(pairs)


def _template_card(type_id: str, upgraded: bool):
    """Build a card's static numbers without advancing the instance counter."""

    from sts2_env.cards import base as card_base
    from sts2_env.cards.factory import create_card
    from sts2_env.core.enums import CardId

    try:
        card_id = CardId[type_id]
    except KeyError:
        return None
    saved = card_base._next_instance_id
    try:
        return create_card(card_id, upgraded=upgraded)
    except Exception:
        return None
    finally:
        card_base._next_instance_id = saved


def _select_menu(decision: CombatDecision) -> CombatAction:
    """Keep a card menu moving with the same reply the combat heuristic uses."""

    choice = decision.state.choice
    if choice is None:
        return _end_or_first(decision)
    if choice.min_select <= 0:
        for row in decision.legal_actions:
            if isinstance(row.action, SkipSelection):
                return row.action
    count = max(choice.min_select, 0)
    wanted = SelectCards(card_refs=tuple(card.ref for card in choice.cards[:count]))
    selected = set(choice.selected)
    # A one-ref SelectCards on an already selected card toggles it back off.
    if not selected.intersection(wanted.card_refs):
        for row in decision.legal_actions:
            if row.action == wanted:
                return row.action
    if selected and len(selected) >= choice.min_select:
        for row in decision.legal_actions:
            if isinstance(row.action, ConfirmSelection):
                return row.action
    for row in decision.legal_actions:
        action = row.action
        if isinstance(action, SelectCards) and not selected.intersection(action.card_refs):
            return action
    for row in decision.legal_actions:
        if isinstance(row.action, ConfirmSelection):
            return row.action
    return _end_or_first(decision)


def _end_or_first(decision: CombatDecision) -> CombatAction:
    for row in decision.legal_actions:
        if isinstance(row.action, EndTurn):
            return row.action
    return decision.legal_actions[0].action


def _require_legal(decision: CombatDecision) -> None:
    if not decision.legal_actions:
        raise ValueError("no legal combat actions")


def _energy_cost(row: LegalAction, card: CardView | None) -> int:
    if row.energy_cost is not None:
        return row.energy_cost
    if card is not None and card.cost is not None:
        return card.cost
    return 0


def _find_card(cards: tuple[CardView, ...], ref: str) -> CardView | None:
    for card in cards:
        if card.ref == ref:
            return card
    return None


def _find_potion(potions: tuple[PotionView, ...], ref: str) -> PotionView | None:
    for potion in potions:
        if potion.ref == ref:
            return potion
    return None


def _living(state: CombatView) -> tuple[CreatureView, ...]:
    return tuple(enemy for enemy in state.enemies if enemy.is_alive)


def _unblocked(hits: list[int], block: int) -> int:
    return max(0, sum(hits) - max(block, 0))


def _absorbed(hits: list[int], hp: int, block: int) -> int:
    pool = max(hp, 0) + max(block, 0)
    dealt = 0
    for hit in hits:
        if hit <= 0 or pool <= 0:
            continue
        chunk = hit if hit < pool else pool
        dealt += chunk
        pool -= chunk
    return dealt


def _hp_after(hits: list[int], hp: int, block: int) -> int:
    lost = max(0, sum(hit for hit in hits if hit > 0) - max(block, 0))
    return max(0, hp - lost)


def _first_present(values: dict[str, int], keys: tuple[str, ...]) -> int:
    for key in keys:
        if key in values:
            return values[key]
    return 0


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _compact(name: str) -> str:
    return name.replace("_", "").replace(" ", "").upper()
