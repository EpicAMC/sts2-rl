"""Walk a fight through the combat transition API.

The executable state is a SimState wrapped around a live CombatState.
simulate asks what one CombatAction does and returns a TransitionResult.
view() is the frozen report of that fight. It is not an input.

Run from the repo root:

    .venv\\Scripts\\python.exe demos\\demo_state_transition.py
"""

from __future__ import annotations

from dataclasses import asdict

import sts2_env.cards.colorless  # noqa: F401  (loads the colorless effect registry)
import sts2_env.cards.silent  # noqa: F401  (loads the Silent effect registry)
import sts2_env.powers  # noqa: F401  (registers power classes)
from sts2_env.agents.actions import CombatAction, EndTurn, PlayCard, SelectCards
from sts2_env.agents.adapters.simulator import decision_from_combat
from sts2_env.agents.adapters.transition import (
    SimState,
    TransitionResult,
    open_state,
    rng_cursors,
    simulate,
)
from sts2_env.agents.decision import CombatDecision
from sts2_env.agents.view import CardView, CombatView, CreatureView
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.core.damage import apply_damage
from sts2_env.core.enums import CardId, CombatSide, PowerId, ValueProp
from sts2_env.core.rng import Rng
from sts2_env.monsters.intents import attack_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState
from sts2_env.run.run_state import RunRngSet

EPISODE = "demo"
PLAYER_ID = 1
BITE = 7


class _RunStreams:
    """The small object CombatState reads when a run rng set is attached."""

    def __init__(self, rng: RunRngSet) -> None:
        self.rng = rng


def main() -> None:
    print("Combat transition demo")
    print("A SimState is the fight simulate accepts and returns.")
    print("view() projects that fight. simulate does not take a CombatView.")
    print("One call applies one player action, then runs until the next")
    print("player action or the end of the fight. The input fight stays put.")
    print()
    print("    state = open_state(combat, episode_id=..., player_id=...)")
    print("    result = simulate(state, action)")
    print("    successor = result.outcomes[0].state")
    print("    later = simulate(successor, next_action)")

    scene_neutralize()
    scene_survivor()
    scene_end_turn()
    scene_splash()


def scene_neutralize() -> None:
    banner("1. Neutralize against a Vulnerable enemy")
    combat = _fight(character_id="Silent")
    card = create_card(CardId.NEUTRALIZE)
    combat.hand = [card]
    combat.energy = 3
    card.owner = combat.player
    enemy = _add_enemy(combat, hp=40)
    enemy.apply_power(PowerId.VULNERABLE, 2, applier=combat.player)

    state = open_state(combat, episode_id=EPISODE, player_id=PLAYER_ID)
    decision = _decision(state)
    action = _legal_play(decision, _hand_card(state.view(), "NEUTRALIZE").ref)
    before = _fingerprint(combat)

    sub("input: open_state borrows the live fight")
    print(f"  state.combat is combat    {state.combat is combat}")
    print(f"  episode_id                {state.episode_id}")
    print(f"  player_id                 {state.player_id}")
    sub("input: state.view()")
    _print_view(state.view())
    sub("input: legal rows from decision_from_combat")
    _print_legal(decision)
    sub("call")
    print(f"  result = simulate(state, { _action_text(action) })")

    result = simulate(state, action)
    again = simulate(state, action)
    sub("output: TransitionResult")
    _print_result(result)
    sub("output: successor view")
    successor = _applied(result)
    _print_view(successor.view())
    played = _hand_card(state.view(), "NEUTRALIZE")
    hp_before = state.view().enemies[0].hp
    hp_after = successor.view().enemies[0].hp
    print()
    print(f"  card view base_damage was {played.base_damage}")
    print(f"  enemy hp {hp_before} -> {hp_after} on the successor")
    print("  the successor view is the fight after the card, including Vulnerable")
    sub("the input fight is the same object, with the same facts")
    _require_same(before, _fingerprint(combat))
    _print_fight(combat)
    sub("a second simulate from the same state")
    print(f"  views equal               {again.outcomes[0].state.view() == successor.view()}")
    print(f"  halt equal                {again.outcomes[0].halt == result.outcomes[0].halt}")
    print(f"  cursors equal             {again.meta.rng_after == result.meta.rng_after}")
    print(f"  successor combats differ  {again.outcomes[0].state.combat is not successor.combat}")
    _require_same(before, _fingerprint(combat))

    sub("call: a bridge ref is not a simulator action")
    illegal = PlayCard(card_ref="bridge:card:1", target_ref=state.view().enemies[0].ref)
    print(f"  rejected = simulate(state, { _action_text(illegal) })")
    rejected = simulate(state, illegal)
    sub("output: TransitionResult")
    _print_result(rejected)
    _require_same(before, _fingerprint(combat))
    print("  input cursors and fight facts are unchanged")


def scene_survivor() -> None:
    banner("2. Survivor opens a menu, then a later call answers it")
    combat = _fight(character_id="Silent")
    survivor = create_card(CardId.SURVIVOR)
    strike = create_card(CardId.STRIKE_SILENT)
    defend = create_card(CardId.DEFEND_SILENT)
    combat.hand = [survivor, strike, defend]
    combat.energy = 3
    for card in combat.hand:
        card.owner = combat.player
    _add_enemy(combat, hp=40)

    state = open_state(combat, episode_id=EPISODE, player_id=PLAYER_ID)
    decision = _decision(state)
    action = _legal_play(decision, _hand_card(state.view(), "SURVIVOR").ref)
    before = _fingerprint(combat)

    sub("input: state.view()")
    _print_view(state.view())
    sub("input: legal rows")
    _print_legal(decision)
    sub("call")
    print(f"  result = simulate(state, { _action_text(action) })")
    result = simulate(state, action)
    choice = _applied(result)
    sub("output: TransitionResult")
    _print_result(result)
    sub("output: choice view")
    _print_view(choice.view())
    _require_same(before, _fingerprint(combat))
    print("  source hand and block are unchanged")
    _print_fight(combat)

    menu_card = choice.view().choice.cards[0]
    select = SelectCards(card_refs=(menu_card.ref,))
    choice_before = _fingerprint(choice.combat)
    sub("call: the next player action is the menu answer")
    print(f"  resolved = simulate(choice, { _action_text(select) })")
    resolved = simulate(choice, select)
    other_ref = choice.view().choice.cards[1].ref
    sibling = simulate(choice, SelectCards(card_refs=(other_ref,)))
    sub("output: TransitionResult")
    _print_result(resolved)
    sub("output: resolved view")
    _print_view(resolved.outcomes[0].state.view())
    print()
    print(f"  discarded on this fork    {menu_card.type_id} {menu_card.ref}")
    print(f"  sibling discarded         {other_ref}")
    print(f"  sibling combat differs    {sibling.outcomes[0].state.combat is not resolved.outcomes[0].state.combat}")
    _require_same(choice_before, _fingerprint(choice.combat))
    _require_same(before, _fingerprint(combat))
    print("  the choice state and the original fight are unchanged")

    sub("call: PlayCard is illegal while the menu is open")
    illegal = PlayCard(card_ref=menu_card.ref, target_ref=choice.view().enemies[0].ref)
    print(f"  rejected = simulate(choice, { _action_text(illegal) })")
    rejected = simulate(choice, illegal)
    sub("output: TransitionResult")
    _print_result(rejected)
    _require_same(choice_before, _fingerprint(choice.combat))


def scene_end_turn() -> None:
    banner("3. EndTurn includes the enemy hit and the next hand")
    combat = _fight(character_id="Silent")
    draw = [create_card(CardId.DEFEND_SILENT) for _ in range(5)]
    combat.hand = []
    combat.draw_pile = list(draw)
    combat.discard_pile = []
    combat.energy = 3
    _add_biting_enemy(combat)
    state = open_state(combat, episode_id=EPISODE, player_id=PLAYER_ID)
    action = EndTurn()
    before = _fingerprint(combat)

    sub("input: state.view()")
    _print_view(state.view())
    sub("call")
    print("  result = simulate(state, EndTurn())")
    result = simulate(state, action)
    successor = _applied(result)
    sub("output: TransitionResult")
    _print_result(result)
    sub("output: successor view")
    _print_view(successor.view())
    print()
    print(f"  source player hp          {combat.player.current_hp}")
    print(f"  successor player hp       {successor.view().player.hp}")
    print(f"  source round              {combat.round_number}")
    print(f"  successor round           {successor.view().round_number}")
    _require_same(before, _fingerprint(combat))
    print("  the source turn has not ended")


def scene_splash() -> None:
    banner("4. Splash rolls offers on the successor, then a select takes one")
    combat = _fight(character_id="Silent")
    splash = create_card(CardId.SPLASH)
    combat.hand = [splash]
    combat.energy = 3
    splash.owner = combat.player
    _add_enemy(combat, hp=40)
    streams = RunRngSet(7)
    combat._primary_player_state.player_state.run_state = _RunStreams(streams)
    state = open_state(combat, episode_id=EPISODE, player_id=PLAYER_ID)
    decision = _decision(state)
    action = _legal_play(decision, _hand_card(state.view(), "SPLASH").ref)
    before = _fingerprint(combat)
    source_generation = streams.combat_card_generation.counter

    sub("input: state.view()")
    _print_view(state.view())
    sub("input: rng cursors on the live fight")
    _print_cursors(rng_cursors(combat))
    sub("call")
    print(f"  result = simulate(state, { _action_text(action) })")
    result = simulate(state, action)
    choice = _applied(result)
    sub("output: TransitionResult")
    _print_result(result)
    sub("output: offered cards on the choice view")
    _print_view(choice.view())
    moved = _cursor(result.meta.rng_after, "combat_card_generation")
    started = _cursor(result.meta.rng_before, "combat_card_generation")
    print()
    print(f"  combat_card_generation    {started.counter} -> {moved.counter} on the successor")
    print(f"  source stream counter     {streams.combat_card_generation.counter}")
    if streams.combat_card_generation.counter != source_generation:
        raise SystemExit("Splash advanced the source combat_card_generation stream")
    _require_same(before, _fingerprint(combat))

    offered = choice.view().choice.cards[0]
    select = SelectCards(card_refs=(offered.ref,))
    sub("call")
    print(f"  resolved = simulate(choice, { _action_text(select) })")
    resolved = simulate(choice, select)
    taken = _applied(resolved)
    sub("output: successor hand")
    _print_view(taken.view())
    print()
    gained = any(card.ref == offered.ref for card in taken.view().hand)
    print(f"  chosen card on the new hand    {gained}  {offered.type_id} {offered.ref}")
    print(f"  source hand                    {[card.card_id.name for card in combat.hand]}")
    _require_same(before, _fingerprint(combat))


def _fight(*, character_id: str) -> CombatState:
    return CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[],
        rng_seed=1,
        character_id=character_id,
    )


def _add_enemy(combat: CombatState, *, hp: int) -> Creature:
    move = MoveState("HIT", lambda _combat: None, [attack_intent(6)])
    ai = MonsterAI({move.state_id: move}, move.state_id, Rng(1))
    enemy = Creature(max_hp=hp, current_hp=hp, side=CombatSide.ENEMY, monster_id="JAW_WORM")
    combat.add_enemy(enemy, ai)
    return enemy


def _add_biting_enemy(combat: CombatState) -> Creature:
    def bite(fight: CombatState) -> None:
        apply_damage(fight.player, BITE, ValueProp.MOVE, fight, fight.enemies[0])

    move = MoveState("HIT", bite, [attack_intent(BITE)], follow_up_id="HIT")
    ai = MonsterAI({move.state_id: move}, move.state_id, Rng(1))
    enemy = Creature(max_hp=40, current_hp=40, side=CombatSide.ENEMY, monster_id="JAW_WORM")
    combat.add_enemy(enemy, ai)
    return enemy


def _decision(state: SimState) -> CombatDecision:
    return decision_from_combat(
        state.combat,
        episode_id=state.episode_id,
        player_id=state.player_id,
    )


def _hand_card(view: CombatView, type_id: str) -> CardView:
    matches = [card for card in view.hand if card.type_id == type_id]
    if len(matches) != 1:
        raise SystemExit(f"expected one {type_id} in hand, found {len(matches)}")
    return matches[0]


def _legal_play(decision: CombatDecision, card_ref: str) -> PlayCard:
    plays = [
        row.action
        for row in decision.legal_actions
        if isinstance(row.action, PlayCard) and row.action.card_ref == card_ref
    ]
    if len(plays) != 1:
        raise SystemExit(f"expected one legal play of {card_ref}, found {len(plays)}")
    return plays[0]


def _applied(result: TransitionResult) -> SimState:
    if result.status != "applied" or len(result.outcomes) != 1:
        raise SystemExit(f"expected one applied outcome, got {result.status} {result.rejection}")
    return result.outcomes[0].state


def _fingerprint(combat: CombatState) -> tuple[object, ...]:
    return (
        id(combat),
        combat.player.current_hp,
        combat.player.block,
        combat.energy,
        combat.round_number,
        tuple(card.instance_id for card in combat.hand),
        tuple(card.instance_id for card in combat.draw_pile),
        tuple(card.instance_id for card in combat.discard_pile),
        tuple(enemy.current_hp for enemy in combat.enemies),
        tuple((cursor.name, cursor.seed, cursor.counter) for cursor in rng_cursors(combat)),
    )


def _require_same(before: tuple[object, ...], after: tuple[object, ...]) -> None:
    if before != after:
        raise SystemExit("input fight changed")


def _print_fight(combat: CombatState) -> None:
    hand = ", ".join(f"{card.card_id.name} sim:card:{card.instance_id}" for card in combat.hand) or "(empty)"
    draw = ", ".join(card.card_id.name for card in combat.draw_pile) or "(empty)"
    discard = ", ".join(card.card_id.name for card in combat.discard_pile) or "(empty)"
    enemy_hp = ", ".join(str(enemy.current_hp) for enemy in combat.enemies)
    cursors = ", ".join(f"{cursor.name}={cursor.counter}" for cursor in rng_cursors(combat))
    print(f"  player hp {combat.player.current_hp}  block {combat.player.block}  energy {combat.energy}  round {combat.round_number}")
    print(f"  hand [{hand}]")
    print(f"  draw [{draw}]")
    print(f"  discard [{discard}]")
    print(f"  enemy hp [{enemy_hp}]")
    print(f"  cursors [{cursors}]")


def _cursor(cursors, name: str):
    return next(cursor for cursor in cursors if cursor.name == name)


def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def sub(title: str) -> None:
    print()
    print(f"-- {title}")


def _action_text(action: CombatAction) -> str:
    data = asdict(action)
    kind = data.pop("kind")
    body = ", ".join(f"{key}={value!r}" for key, value in data.items())
    return f"{kind}({body})" if body else f"{kind}()"


def _print_legal(decision: CombatDecision) -> None:
    for row in decision.legal_actions:
        print(f"  {row.summary}")
        print(f"    {_action_text(row.action)}")


def _print_cursors(cursors) -> None:
    for cursor in cursors:
        print(f"  {cursor.name:<28} seed {cursor.seed:<12} counter {cursor.counter}")


def _print_result(result: TransitionResult) -> None:
    print(f"  status        {result.status}")
    print(f"  action        {_action_text(result.action)}")
    print(f"  rejection     {result.rejection}")
    print(f"  outcomes      {len(result.outcomes)}")
    for index, outcome in enumerate(result.outcomes):
        print(f"  outcome[{index}].probability   {outcome.probability}")
        print(f"  outcome[{index}].halt          {outcome.halt}")
    meta = result.meta
    print(f"  deterministic {meta.deterministic}")
    print(f"  opened_choice {meta.opened_choice}")
    print(f"  combat_over   {meta.combat_over}")
    print(f"  player_won    {meta.player_won}")
    print(f"  prompt        {meta.prompt}")
    print("  rng_before")
    _print_cursors(meta.rng_before)
    print("  rng_after")
    _print_cursors(meta.rng_after)


def _print_view(view: CombatView) -> None:
    print(f"  source {view.source}   episode {view.episode_id}   round {view.round_number}")
    print(f"  energy {view.energy}/{view.max_energy}")
    print("  player")
    _print_creature(view.player)
    print("  hand")
    if view.hand:
        for card in view.hand:
            _print_card(card)
    else:
        print("    (empty)")
    print(f"  draw {view.draw_count} {list(view.draw_ids or ())}")
    print(f"  discard {view.discard_count} {list(view.discard_ids or ())}")
    if view.potions:
        print("  potions")
        for potion in view.potions:
            print(f"    {potion.ref}  {potion.potion_id}  slot {potion.slot}")
    print("  enemies")
    for enemy in view.enemies:
        _print_creature(enemy)
    if view.choice is None:
        print("  choice  none")
        return
    choice = view.choice
    print(f"  choice  {choice.prompt!r}  select {choice.min_select}..{choice.max_select}")
    for card in choice.cards:
        _print_card(card)


def _print_creature(creature: CreatureView) -> None:
    powers = ", ".join(f"{name} {amount}" for name, amount in creature.powers) or "none"
    intents = ", ".join(
        f"{intent.intent} {intent.damage}x{intent.hits}" for intent in creature.intents
    ) or "none"
    print(
        f"    {creature.ref}  {creature.type_id}  "
        f"{creature.hp}/{creature.max_hp}  block {creature.block}  "
        f"powers [{powers}]  intents [{intents}]"
    )


def _print_card(card: CardView) -> None:
    extras: list[str] = []
    if card.cost is not None:
        extras.append(f"cost {card.cost}")
    if card.base_damage is not None:
        extras.append(f"base_damage {card.base_damage}")
    if card.base_block is not None:
        extras.append(f"base_block {card.base_block}")
    if card.playable is not None:
        extras.append("playable" if card.playable else "unplayable")
    tail = "  ".join(extras)
    print(f"    {card.ref}  {card.type_id}  {tail}".rstrip())


if __name__ == "__main__":
    main()
