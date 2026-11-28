"""Small combat heuristic.

On a card menu, return ``SelectCards`` of the first ``min_select`` refs when
that action is legal (the bridge reply). Otherwise return the first legal
``SelectCards``, which is one simulator toggle. Outside a menu, play the first
attack whose base damage covers the target's HP and block, else the first
legal card, else end the turn.
"""

from __future__ import annotations

from sts2_env.agents.actions import CombatAction, EndTurn, PlayCard, SelectCards, SkipSelection
from sts2_env.agents.decision import CombatDecision
from sts2_env.agents.view import CardView, ChoiceView, CombatView, CreatureView


class HeuristicCombatAgent:
    def act(self, decision: CombatDecision) -> CombatAction:
        if decision.state.choice is not None:
            return self._choose(decision, decision.state.choice)
        for row in decision.legal_actions:
            if isinstance(row.action, PlayCard) and _kills(decision.state, row.action):
                return row.action
        for row in decision.legal_actions:
            if isinstance(row.action, PlayCard):
                return row.action
        for row in decision.legal_actions:
            if isinstance(row.action, EndTurn):
                return row.action
        if not decision.legal_actions:
            raise ValueError("no legal combat actions")
        return decision.legal_actions[0].action

    def _choose(self, decision: CombatDecision, choice: ChoiceView) -> CombatAction:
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
        if not decision.legal_actions:
            raise ValueError("no legal combat actions")
        return decision.legal_actions[0].action


def _kills(state: CombatView, action: PlayCard) -> bool:
    if action.target_ref is None:
        return False
    card = _find_card(state.hand, action.card_ref)
    enemy = _find_creature(state.enemies, action.target_ref)
    if card is None or enemy is None or not enemy.is_alive:
        return False
    if (card.card_type or "").upper() != "ATTACK" or card.base_damage is None:
        return False
    return card.base_damage >= enemy.hp + max(enemy.block, 0)


def _find_card(cards: tuple[CardView, ...], ref: str) -> CardView | None:
    for card in cards:
        if card.ref == ref:
            return card
    return None


def _find_creature(creatures: tuple[CreatureView, ...], ref: str) -> CreatureView | None:
    for creature in creatures:
        if creature.ref == ref:
            return creature
    return None
