"""Shared scoring for the one-step block and damage heuristics.

Both hosts hand the agent a ``CombatDecision``. Incoming attack numbers are
read off that view. A simulator intent stores the move's base damage, so
strength, weak, and vulnerable are applied here. A bridge intent stores the
damage the live client already computed, so those powers are not applied a
second time. A hypothetical debuff inverts that reported hit and recomputes it.

This is a greedy estimate. It does not search, roll out, or value cards a
generated card would itself create.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache

from sts2_env.agents.actions import (
    CombatAction,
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
    """Play the best block-efficiency action while more than half of it is used.

    The comparison uses the single best defensive action. When that action's
    prevented damage is at most half of its defensive output, later defensive
    actions are left unplayed and the turn switches to damage efficiency.
    """

    _require_legal(decision)
    if decision.state.choice is not None:
        return _select_menu(decision)
    scores = evaluate_decision(decision)
    defensive = [score for score in scores if score.total_defensive_value > 0]
    if defensive:
        best = max(defensive, key=lambda score: (score.block_efficiency, -score.index))
        if best.effective_block > 0.5 * best.total_defensive_value:
            return best.action
    return _select_offense_or_end(decision, scores)


def select_underblock(decision: CombatDecision) -> CombatAction:
    """Spend the best block-efficiency action while any incoming damage remains."""

    _require_legal(decision)
    if decision.state.choice is not None:
        return _select_menu(decision)
    scores = evaluate_decision(decision)
    if unblocked_incoming(decision.state) > 0:
        defensive = [score for score in scores if score.effective_block > 0]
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
    offensive = [score for score in scores if score.expected_damage > 0]
    if offensive:
        best = max(offensive, key=lambda score: (score.damage_efficiency, -score.index))
        return best.action
    return _end_or_first(decision)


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
    return _score_parts(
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
        state, block_amount, weak, strength_loss, mode, targets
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
) -> tuple[float, float]:
    before_hits = _incoming_hits(state, {})
    before_raw = sum(before_hits)
    before_hp = _unblocked(before_hits, state.player.block)
    groups = _debuff_groups(mode, targets, weak, strength_loss)
    if not groups:
        after_hp = _unblocked(before_hits, state.player.block + block_amount)
        # The caller adds ``block_amount`` itself. This return is the debuff part.
        return max(0.0, before_hp - after_hp), 0.0
    prevented: list[float] = []
    equivalent: list[float] = []
    for adjustments in groups:
        after_hits = _incoming_hits(state, adjustments)
        after_hp = _unblocked(after_hits, state.player.block + block_amount)
        prevented.append(max(0.0, float(before_hp - after_hp)))
        equivalent.append(max(0.0, float(before_raw - sum(after_hits))))
    return _mean(prevented), _mean(equivalent)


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
    living = _living(state)
    if not living or (damage <= 0 and poison <= 0):
        return 0.0
    return float(
        max(
            _damage_to_creature(state.player, enemy, damage, hits, poison, unpowered=unpowered)
            for enemy in living
        )
    )


def _debuff_targets(state: CombatView, profile: _Profile) -> tuple[CreatureView, ...]:
    living = _living(state)
    if profile.target.upper() == "ALL_ENEMIES":
        return living
    return living[:1]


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


def _incoming_hits(state: CombatView, adjustments: dict[str, _Adjust]) -> list[int]:
    hits: list[int] = []
    for enemy in state.enemies:
        if not enemy.is_alive:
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
    for row in decision.legal_actions:
        if row.action == wanted:
            return row.action
    for row in decision.legal_actions:
        if isinstance(row.action, SelectCards):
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
