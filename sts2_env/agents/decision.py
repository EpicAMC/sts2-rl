"""The decision handed to an agent, and the host's legal rows."""

from __future__ import annotations

from dataclasses import dataclass

from sts2_env.agents.actions import CombatAction, SelectCards
from sts2_env.agents.view import CombatView


@dataclass(frozen=True, slots=True)
class LegalAction:
    """One executable row. There is no id field. Identity is ``action``."""

    action: CombatAction
    summary: str
    energy_cost: int | None = None
    star_cost: int | None = None
    source_pile: str | None = None
    prompt: str | None = None
    zone_index: int | None = None


@dataclass(frozen=True, slots=True)
class CombatDecision:
    state: CombatView
    legal_actions: tuple[LegalAction, ...]


def normalize_action(action: CombatAction, state: CombatView) -> CombatAction:
    """Rewrite a card selection into ``ChoiceView.cards`` order.

    ``PendingCardChoice.selected_indices`` is a set. Tuple equality has to
    match the order the game will apply, so a returned permutation is not a
    second move.
    """

    if not isinstance(action, SelectCards) or state.choice is None:
        return action
    order = {card.ref: index for index, card in enumerate(state.choice.cards)}
    refs = tuple(sorted(action.card_refs, key=lambda ref: (order.get(ref, 10**9), ref)))
    if refs == action.card_refs:
        return action
    return SelectCards(card_refs=refs)


def is_legal(decision: CombatDecision, action: CombatAction) -> bool:
    canonical = normalize_action(action, decision.state)
    return any(canonical == item.action for item in decision.legal_actions)


def dedupe_legal(rows: list[LegalAction]) -> tuple[LegalAction, ...]:
    kept: list[LegalAction] = []
    seen: set[CombatAction] = set()
    for row in rows:
        if row.action in seen:
            continue
        seen.add(row.action)
        kept.append(row)
    return tuple(kept)
