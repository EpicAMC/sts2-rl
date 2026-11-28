"""Seeded combat transitions. ``simulate`` asks; ``apply`` commits.

Callers import this module by path. It is not exported from ``sts2_env.agents``
or ``sts2_env.agents.adapters``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

import sts2_env.cards.base as card_base
from sts2_env.agents.actions import CombatAction
from sts2_env.agents.adapters.simulator import apply, decision_from_combat
from sts2_env.agents.decision import normalize_action
from sts2_env.agents.view import CombatView
from sts2_env.cards.base import CardInstance
from sts2_env.core.combat import CardPlayFinishedEntry, CardPlayStartedEntry, CombatState
from sts2_env.core.creature import Creature, get_power_class
from sts2_env.core.rng import Rng


@dataclass(frozen=True, slots=True)
class RngCursor:
    name: str
    seed: int
    counter: int


@dataclass(frozen=True, slots=True)
class TransitionMeta:
    deterministic: bool
    opened_choice: bool
    combat_over: bool
    player_won: bool | None
    rng_before: tuple[RngCursor, ...]
    rng_after: tuple[RngCursor, ...]
    prompt: str | None = None


class SimState:
    """Executable fight handle. Replay bookkeeping stays on the adapter."""

    combat: CombatState
    episode_id: str | None
    player_id: int | None
    _replay: tuple[SimState, tuple[CombatAction, ...]] | None
    _mint_before: int | None

    def __init__(
        self,
        combat: CombatState,
        *,
        episode_id: str | None = None,
        player_id: int | None = None,
    ) -> None:
        self.combat = combat
        self.episode_id = episode_id
        self.player_id = player_id
        self._replay = None
        self._mint_before = None

    def view(self) -> CombatView:
        """``decision_from_combat(self.combat).state``, with the stored ids."""

        return decision_from_combat(
            self.combat,
            episode_id=self.episode_id,
            player_id=self.player_id,
        ).state


@dataclass
class TransitionOutcome:
    probability: float
    state: SimState
    halt: Literal["awaiting_action", "awaiting_choice", "combat_over"]


@dataclass(frozen=True, slots=True)
class TransitionResult:
    action: CombatAction
    status: Literal["applied", "rejected"]
    outcomes: tuple[TransitionOutcome, ...]
    rejection: str | None
    meta: TransitionMeta


def _is_clean_player_wait(combat: CombatState) -> bool:
    return (
        combat._pending_play is None
        and combat._pending_draw is None
        and combat._pending_turn_setup is None
        and combat.pending_choice is None
    )


def _require_clean_player_wait(combat: CombatState) -> None:
    if not _is_clean_player_wait(combat):
        raise ValueError("combat is not a clean player wait")


_COMBAT_RNG_STREAMS = (
    "shuffle",
    "combat_targets",
    "combat_card_selection",
    "combat_card_generation",
    "combat_energy_costs",
    "combat_potion_generation",
    "combat_orbs",
    "monster_ai",
)

_CARD_FIELDS = {item.name for item in fields(CardInstance)}


class _CopiedRunState:
    """Stand-in whose ``rng`` is a private copy of the source run streams."""

    __slots__ = ("rng",)

    def __init__(self, rng: object) -> None:
        self.rng = rng


def _attached_run_rng(combat: CombatState) -> object | None:
    player_state = getattr(getattr(combat, "_primary_player_state", None), "player_state", None)
    run_state = getattr(player_state, "run_state", None)
    return getattr(run_state, "rng", None)


def rng_cursors(combat: CombatState) -> tuple[RngCursor, ...]:
    """Streams this fight can draw. One ``combat`` cursor when no run set is attached."""

    rng = combat.rng
    cursors = [RngCursor("combat", rng.seed, rng.counter)]
    rng_set = _attached_run_rng(combat)
    if rng_set is None:
        return (cursors[0],)
    for name in _COMBAT_RNG_STREAMS:
        stream = getattr(rng_set, name)
        cursors.append(RngCursor(name, stream.seed, stream.counter))
    cursors.sort(key=lambda cursor: cursor.name)
    return tuple(cursors)


def _shell(state: CombatState) -> CombatState:
    """New fight shell. Its constructed player is discarded by the copy."""

    return CombatState(
        player_hp=state.player.current_hp,
        player_max_hp=state.player.max_hp,
        deck=[],
        rng_seed=state.rng.seed,
        gold=state.gold,
        character_id=state.character_id,
        ascension_level=state.ascension_level,
        room=state.room,
        max_potion_slots=state.max_potion_slots,
    )


def _index_value(value: object, creatures: dict[int, Creature], cards: dict[int, CardInstance], seen: set[int]) -> None:
    if value is None or isinstance(value, (int, float, str, bool, bytes)):
        return
    if isinstance(value, (Rng, CombatState)) or type(value).__name__ in {"RunState", "RunRngSet"}:
        return
    if callable(value):
        return
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    if isinstance(value, Creature):
        creatures[identity] = value
        _index_value(value.pet_owner, creatures, cards, seen)
        _index_value(value.owner, creatures, cards, seen)
        for power in value.powers.values():
            _index_value(power, creatures, cards, seen)
        return
    if isinstance(value, CardInstance):
        cards[identity] = value
        _index_value(getattr(value, "owner", None), creatures, cards, seen)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _index_value(item, creatures, cards, seen)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _index_value(key, creatures, cards, seen)
            _index_value(item, creatures, cards, seen)
        return
    if hasattr(value, "__dict__"):
        for item in vars(value).values():
            _index_value(item, creatures, cards, seen)


def _index_fight(state: CombatState) -> tuple[dict[int, Creature], dict[int, CardInstance]]:
    creatures: dict[int, Creature] = {}
    cards: dict[int, CardInstance] = {}
    seen: set[int] = set()
    roots: list[object] = [
        state._root_player,
        state._acting_player,
        state.allies,
        state.enemies,
        state.osty,
        state._combat_player_state_by_creature,
        state._energy_spent_this_turn,
        state._after_energy_reset_owners_this_turn,
        state._draw_events_combat,
        state._damage_events_this_turn,
        state._damage_events_combat,
        state._block_events_this_turn,
        state._draw_events_this_turn,
        state._exhaust_events_this_turn,
        state._discard_events_this_turn,
        state._stars_gained_this_turn,
        state._power_events_this_turn,
        state._generated_cards_combat,
        state._played_cards_this_turn,
        state._played_cards_combat,
        state._card_play_finished_entries_combat,
        state._card_play_starts_this_turn,
        state._card_play_round_counts,
        state._active_card_source,
        state._active_card_target,
        state._card_being_played_for_cost,
        state._attack_context_stack,
        state._pending_auto_attack,
        state._orb_channel_events_combat,
    ]
    for player in state.combat_player_states:
        roots.extend((
            player.creature,
            player.player_state.deck,
            player.starting_deck,
            player.hand,
            player.draw,
            player.discard,
            player.exhaust,
            player.play,
            player.relics,
            player.potions,
        ))
    for root in roots:
        _index_value(root, creatures, cards, seen)
    return creatures, cards


def _remap(
    value: object,
    creatures: dict[int, Creature],
    cards: dict[int, CardInstance],
    source: CombatState,
    clone: CombatState,
) -> object:
    if value is None or isinstance(value, (int, float, str, bool, bytes)):
        return value
    if value is source:
        return clone
    if isinstance(value, Creature):
        return creatures[id(value)]
    if isinstance(value, CardInstance):
        return cards[id(value)]
    if isinstance(value, dict):
        return {
            _remap(key, creatures, cards, source, clone): _remap(item, creatures, cards, source, clone)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_remap(item, creatures, cards, source, clone) for item in value]
    if isinstance(value, tuple):
        return tuple(_remap(item, creatures, cards, source, clone) for item in value)
    if isinstance(value, set):
        return {_remap(item, creatures, cards, source, clone) for item in value}
    if isinstance(value, frozenset):
        return frozenset(_remap(item, creatures, cards, source, clone) for item in value)
    return value


def _mapped_creature(creature: Creature | None, creatures: dict[int, Creature]) -> Creature | None:
    if creature is None:
        return None
    return creatures[id(creature)]


def _mapped_cards(cards: list[CardInstance], copies: dict[int, CardInstance]) -> list[CardInstance]:
    return [copies[id(card)] for card in cards]


def _copy_creature(source: Creature, clone: CombatState) -> Creature:
    copied = Creature(
        max_hp=source.max_hp,
        current_hp=source.current_hp,
        side=source.side,
        is_player=source.is_player,
        monster_id=source.monster_id,
        combat_id=source.combat_id,
    )
    copied.block = source.block
    copied.stars = source.stars
    copied.is_pet = source.is_pet
    copied.is_osty = source.is_osty
    copied.escaped = source.escaped
    copied._death_processed = source._death_processed
    copied.combat_state = clone
    return copied


def _copy_powers(
    source: Creature,
    creatures: dict[int, Creature],
    cards: dict[int, CardInstance],
    combat: CombatState,
    clone: CombatState,
) -> dict:
    if not source.powers:
        return {}
    import sts2_env.powers  # noqa: F401  (registers power classes)

    powers = {}
    for power_id, power in source.powers.items():
        cls = get_power_class(power.power_id) or type(power)
        try:
            copied = cls(power.amount)
        except TypeError:
            copied = object.__new__(cls)
        for key, value in vars(power).items():
            setattr(copied, key, _remap(value, creatures, cards, combat, clone))
        powers[power_id] = copied
    return powers


def _wire_creatures(
    sources: dict[int, Creature],
    copies: dict[int, Creature],
    cards: dict[int, CardInstance],
    combat: CombatState,
    clone: CombatState,
) -> None:
    for identity, source in sources.items():
        copied = copies[identity]
        copied.pet_owner = _mapped_creature(source.pet_owner, copies)
        copied.owner = _mapped_creature(source.owner, copies)
        copied.powers = _copy_powers(source, copies, cards, combat, clone)


def _copy_card_fields(source: CardInstance) -> CardInstance:
    payload = {}
    for item in fields(source):
        value = getattr(source, item.name)
        if item.name in {"enchantments", "effect_vars", "combat_vars"}:
            value = dict(value)
        payload[item.name] = value
    copied = CardInstance(**payload)
    copied.tags = source.tags
    copied.has_turn_end_in_hand_effect = source.has_turn_end_in_hand_effect
    copied.original_cost = source.original_cost
    return copied


def _wire_cards(
    sources: dict[int, CardInstance],
    copies: dict[int, CardInstance],
    creatures: dict[int, Creature],
    combat: CombatState,
    clone: CombatState,
) -> None:
    for identity, source in sources.items():
        copied = copies[identity]
        copied.enchantments = _remap(source.enchantments, creatures, copies, combat, clone)
        copied.effect_vars = _remap(source.effect_vars, creatures, copies, combat, clone)
        copied.combat_vars = _remap(source.combat_vars, creatures, copies, combat, clone)
        if hasattr(source, "owner"):
            owner = source.owner
            copied.owner = creatures[id(owner)] if isinstance(owner, Creature) else owner
        for key, value in vars(source).items():
            if key in _CARD_FIELDS or key == "owner":
                continue
            setattr(copied, key, _remap(value, creatures, copies, combat, clone))


def _copy_relic(relic: object, creatures: dict[int, Creature], cards: dict[int, CardInstance], combat: CombatState, clone: CombatState):
    from sts2_env.relics.registry import create_relic_by_name

    copied = create_relic_by_name(relic.relic_id)
    for key, value in vars(relic).items():
        setattr(copied, key, _remap(value, creatures, cards, combat, clone))
    return copied


def _copy_potion(potion: object, creatures: dict[int, Creature]):
    if potion is None:
        return None
    from sts2_env.potions.base import PotionInstance

    copied = PotionInstance(model=potion.model, slot_index=potion.slot_index)
    owner = getattr(potion, "owner", None)
    if isinstance(owner, Creature):
        copied.owner = creatures[id(owner)]
    return copied


def _copy_orb_queue(queue: object):
    if queue is None:
        return None
    from sts2_env.orbs.all import create_orb
    from sts2_env.orbs.base import OrbQueue

    copied = OrbQueue(queue.capacity)
    copied.capacity = queue.capacity
    for orb in queue.orbs:
        new_orb = create_orb(orb.orb_type)
        override = getattr(orb, "_evoke_override", None)
        if override is not None:
            new_orb._evoke_override = override
        copied.orbs.append(new_orb)
    return copied


def _copy_rng(rng: Rng) -> Rng:
    return Rng(rng.seed, counter=rng.counter)


def _copy_run_rng_set(rng_set: object) -> object:
    copied = object.__new__(type(rng_set))
    streams: dict[int, Rng] = {}

    def copy_stream(rng: Rng) -> Rng:
        existing = streams.get(id(rng))
        if existing is None:
            existing = _copy_rng(rng)
            streams[id(rng)] = existing
        return existing

    for name, value in vars(rng_set).items():
        if isinstance(value, Rng):
            setattr(copied, name, copy_stream(value))
        elif isinstance(value, dict):
            setattr(
                copied,
                name,
                {key: copy_stream(item) if isinstance(item, Rng) else item for key, item in value.items()},
            )
        else:
            setattr(copied, name, value)
    return copied


def _copy_run_state(player_state: object, cache: dict[int, _CopiedRunState]) -> _CopiedRunState | None:
    run_state = getattr(player_state, "run_state", None)
    rng_set = getattr(run_state, "rng", None)
    if run_state is None or rng_set is None:
        return None
    key = id(run_state)
    copied = cache.get(key)
    if copied is None:
        copied = _CopiedRunState(_copy_run_rng_set(rng_set))
        cache[key] = copied
    return copied


def _copy_player(
    source,
    clone: CombatState,
    creatures: dict[int, Creature],
    cards: dict[int, CardInstance],
    run_cache: dict[int, _CopiedRunState],
    combat: CombatState,
):
    from sts2_env.run.run_state import PlayerState

    src_player = source.player_state
    creature = creatures[id(source.creature)]
    player = PlayerState(
        player_id=src_player.player_id,
        character_id=src_player.character_id,
        max_hp=src_player.max_hp,
        current_hp=src_player.current_hp,
        gold=src_player.gold,
        deck=_mapped_cards(src_player.deck, cards),
        relics=list(src_player.relics),
        potions=[],
        max_potion_slots=src_player.max_potion_slots,
        max_energy=src_player.max_energy,
        base_orb_slot_count=src_player.base_orb_slot_count,
    )
    player.combat_state = clone
    player.run_state = _copy_run_state(src_player, run_cache)
    hand = _mapped_cards(source.hand, cards)
    draw = _mapped_cards(source.draw, cards)
    discard = _mapped_cards(source.discard, cards)
    exhaust = _mapped_cards(source.exhaust, cards)
    play = _mapped_cards(source.play, cards)
    starting = _mapped_cards(source.starting_deck, cards)
    relics = [_copy_relic(relic, creatures, cards, combat, clone) for relic in source.relics]
    potions = [_copy_potion(potion, creatures) for potion in source.potions]
    from sts2_env.core.combat_player import CombatPlayerState

    copied = CombatPlayerState(
        player_state=player,
        creature=creature,
        starting_deck=starting,
        hand=hand,
        draw=draw,
        discard=discard,
        exhaust=exhaust,
        play=play,
        relics=relics,
        potions=potions,
        max_potion_slots=source.max_potion_slots,
        energy=source.energy,
        stars=source.stars,
        base_max_energy=source.base_max_energy,
        orb_queue=_copy_orb_queue(source.orb_queue),
    )
    copied.starting_deck = starting
    copied.relics = relics
    copied.potions = potions
    for potion in potions:
        if potion is not None:
            potion.owner = creature
    copied.energy = source.energy
    copied.stars = source.stars
    copied.base_max_energy = source.base_max_energy
    copied.max_potion_slots = source.max_potion_slots
    copied.zone_map["hand"] = copied.hand
    copied.zone_map["draw"] = copied.draw
    copied.zone_map["discard"] = copied.discard
    copied.zone_map["exhaust"] = copied.exhaust
    return copied


def _install_players(
    state: CombatState,
    clone: CombatState,
    creatures: dict[int, Creature],
    cards: dict[int, CardInstance],
) -> None:
    run_cache: dict[int, _CopiedRunState] = {}
    primary = _copy_player(state._primary_player_state, clone, creatures, cards, run_cache, state)
    clone._root_player = primary.creature
    clone._primary_player_state = primary
    clone._combat_player_state_by_creature = {primary.creature: primary}
    clone._ally_player_states = []
    clone._ally_player_zones = {}
    for ally in state._ally_player_states:
        copied = _copy_player(ally, clone, creatures, cards, run_cache, state)
        clone._ally_player_states.append(copied)
        clone._combat_player_state_by_creature[copied.creature] = copied
        clone._ally_player_zones[copied.creature] = copied.zone_map
    if state._acting_player is None:
        clone._acting_player = None
        clone._acting_player_state = None
        return
    acting = creatures[id(state._acting_player)]
    clone._acting_player = acting
    clone._acting_player_state = clone._combat_player_state_by_creature.get(acting)


def _copy_monster_state(monster_state: object) -> object:
    copied = object.__new__(type(monster_state))
    for key, value in vars(monster_state).items():
        if isinstance(value, list):
            setattr(copied, key, list(value))
        else:
            setattr(copied, key, value)
    return copied


def _copy_monster_ai(ai: object) -> object:
    from sts2_env.monsters.state_machine import MonsterAI

    copied = object.__new__(MonsterAI)
    copied.states = {state_id: _copy_monster_state(monster_state) for state_id, monster_state in ai.states.items()}
    copied.state_log = list(ai.state_log)
    copied._current_state_id = ai._current_state_id
    copied._performed_first_move = ai._performed_first_move
    return copied


def _install_enemies(state: CombatState, clone: CombatState, creatures: dict[int, Creature]) -> None:
    clone.enemies = [creatures[id(enemy)] for enemy in state.enemies]
    clone.enemy_ais = {combat_id: _copy_monster_ai(ai) for combat_id, ai in state.enemy_ais.items()}
    clone.allies = [creatures[id(ally)] for ally in state.allies]
    clone.osty = creatures[id(state.osty)] if state.osty is not None else None


def _copy_attack(attack: object, creatures: dict[int, Creature], cards: dict[int, CardInstance]):
    if attack is None:
        return None
    from sts2_env.core.attack import AttackContext
    from sts2_env.core.damage import DamageResult

    model = attack.model_source
    if isinstance(model, CardInstance):
        model = cards[id(model)]
    elif isinstance(model, Creature):
        model = creatures[id(model)]
    return AttackContext(
        attacker=_mapped_creature(attack.attacker, creatures),
        target=_mapped_creature(attack.target, creatures),
        damage_props=attack.damage_props,
        model_source=model,
        results=[
            DamageResult(
                target=creatures[id(result.target)],
                blocked=result.blocked,
                hp_lost=result.hp_lost,
                was_killed=result.was_killed,
                unblocked_damage=result.unblocked_damage,
                overkill_damage=result.overkill_damage,
                was_block_broken=result.was_block_broken,
                was_fully_blocked=result.was_fully_blocked,
            )
            for result in attack.results
        ],
    )


def _install_facts(
    state: CombatState,
    clone: CombatState,
    creatures: dict[int, Creature],
    cards: dict[int, CardInstance],
) -> None:
    clone.round_number = state.round_number
    clone.current_side = state.current_side
    clone.is_over = state.is_over
    clone.player_won = state.player_won
    clone.turn_count = state.turn_count
    clone.in_play_phase = state.in_play_phase
    clone._combat_started = state._combat_started
    clone.ascension_level = state.ascension_level
    clone.extra_card_rewards = state.extra_card_rewards
    clone._legacy_extra_card_rewards = state._legacy_extra_card_rewards
    clone._exhaust_count_this_combat = state._exhaust_count_this_combat
    clone._end_turn_after_play = state._end_turn_after_play
    clone.pending_choice = None
    clone._pending_play = None
    clone._pending_draw = None
    clone._pending_turn_setup = None
    clone.rng = _copy_rng(state.rng)

    def copied(value: object) -> object:
        return _remap(value, creatures, cards, state, clone)

    clone._pending_retain_count = copied(state._pending_retain_count)
    clone._played_cards_this_turn = copied(state._played_cards_this_turn)
    clone._played_cards_combat = copied(state._played_cards_combat)
    clone._energy_spent_this_turn = copied(state._energy_spent_this_turn)
    clone._card_play_round_counts = copied(state._card_play_round_counts)
    clone._damage_events_this_turn = copied(state._damage_events_this_turn)
    clone._damage_events_combat = copied(state._damage_events_combat)
    clone._block_events_this_turn = copied(state._block_events_this_turn)
    clone._draw_events_this_turn = copied(state._draw_events_this_turn)
    clone._draw_events_combat = copied(state._draw_events_combat)
    clone._exhaust_events_this_turn = copied(state._exhaust_events_this_turn)
    clone._discard_events_this_turn = copied(state._discard_events_this_turn)
    clone._stars_gained_this_turn = copied(state._stars_gained_this_turn)
    clone._power_events_this_turn = copied(state._power_events_this_turn)
    clone._generated_cards_combat = copied(state._generated_cards_combat)
    clone._after_energy_reset_owners_this_turn = copied(state._after_energy_reset_owners_this_turn)
    clone._orb_channel_events_combat = copied(state._orb_channel_events_combat)
    clone._active_card_source = copied(state._active_card_source)
    clone._active_card_target = copied(state._active_card_target)
    clone._card_being_played_for_cost = copied(state._card_being_played_for_cost)
    clone._card_play_starts_this_turn = [
        CardPlayStartedEntry(cards[id(entry.card)], entry.is_first_in_series, entry.energy_value)
        for entry in state._card_play_starts_this_turn
    ]
    clone._card_play_finished_entries_combat = [
        CardPlayFinishedEntry(cards[id(entry.card)], entry.was_ethereal, entry.round_number)
        for entry in state._card_play_finished_entries_combat
    ]
    clone._attack_context_stack = [_copy_attack(attack, creatures, cards) for attack in state._attack_context_stack]
    clone._pending_auto_attack = _copy_attack(state._pending_auto_attack, creatures, cards)


def open_state(
    combat: CombatState,
    *,
    episode_id: str | None = None,
    player_id: int | None = None,
) -> SimState:
    """Wrap a live fight that is at a clean player wait. Does not copy."""

    _require_clean_player_wait(combat)
    return SimState(combat, episode_id=episode_id, player_id=player_id)


def clone_combat(state: CombatState) -> CombatState:
    """Logical copy of a clean player wait. Independent objects. Same instance ids."""

    _require_clean_player_wait(state)
    clone = _shell(state)
    creature_sources, card_sources = _index_fight(state)
    creature_copies = {
        identity: _copy_creature(source, clone) for identity, source in creature_sources.items()
    }
    card_copies = {identity: _copy_card_fields(source) for identity, source in card_sources.items()}
    _wire_creatures(creature_sources, creature_copies, card_copies, state, clone)
    _wire_cards(card_sources, card_copies, creature_copies, state, clone)
    _install_players(state, clone, creature_copies, card_copies)
    _install_enemies(state, clone, creature_copies)
    _install_facts(state, clone, creature_copies, card_copies)
    return clone


def _call_ids(
    state: SimState,
    episode_id: str | None,
    player_id: int | None,
) -> tuple[str | None, int | None]:
    if episode_id is None:
        episode_id = state.episode_id
    if player_id is None:
        player_id = state.player_id
    return episode_id, player_id


def _halt_of(combat: CombatState) -> Literal["awaiting_action", "awaiting_choice", "combat_over"]:
    if combat.is_over:
        return "combat_over"
    if combat.pending_choice is not None:
        return "awaiting_choice"
    return "awaiting_action"


def _wrap_fork(
    fork: CombatState,
    *,
    episode_id: str | None,
    player_id: int | None,
    replay: tuple[SimState, tuple[CombatAction, ...]],
    mint_before: int,
) -> SimState:
    """Wrap the fight ``apply`` stopped on.

    A clean wait goes through ``open_state``, so ``_replay`` stays ``None``.
    A paused fight keeps the ancestor and the suffix that reproduce it. ``view``
    reads ``fork`` directly.
    """

    if _is_clean_player_wait(fork):
        return open_state(fork, episode_id=episode_id, player_id=player_id)
    wrapped = SimState(fork, episode_id=episode_id, player_id=player_id)
    wrapped._replay = replay
    wrapped._mint_before = mint_before
    return wrapped


def _fork_and_apply(
    ancestor: SimState,
    suffix: tuple[CombatAction, ...],
    action: CombatAction,
    *,
    player_id: int | None,
    mint_before: int,
) -> CombatState:
    """Clone the clean ancestor, replay ``suffix``, then apply ``action``.

    The card-instance counter is rewound so a replayed generation mints the
    same ids the first fork did, then restored to the high-water mark. The
    resolver and ``_pending_turn_setup`` are never copied.
    """

    saved = card_base._next_instance_id
    card_base._next_instance_id = mint_before
    try:
        fork = clone_combat(ancestor.combat)
        for prior in (*suffix, action):
            if not apply(fork, prior, player_id=player_id):
                raise RuntimeError("apply returned False for a legal action")
        return fork
    finally:
        card_base._next_instance_id = max(card_base._next_instance_id, saved)


def _rejected(action: CombatAction, cursors: tuple[RngCursor, ...]) -> TransitionResult:
    return TransitionResult(
        action=action,
        status="rejected",
        outcomes=(),
        rejection="not a legal action",
        meta=TransitionMeta(
            deterministic=True,
            opened_choice=False,
            combat_over=False,
            player_won=None,
            rng_before=cursors,
            rng_after=cursors,
        ),
    )


def simulate(
    state: SimState,
    action: CombatAction,
    *,
    episode_id: str | None = None,
    player_id: int | None = None,
) -> TransitionResult:
    """One seeded successor. The input state is unchanged.

    Legality is checked on ``state.combat`` before any fork. A clean wait is
    cloned. A paused wait is rebuilt by replaying its private suffix onto a
    clone of the clean ancestor, then applying ``action``.
    """

    episode_id, player_id = _call_ids(state, episode_id, player_id)
    cursors = rng_cursors(state.combat)
    decision = decision_from_combat(
        state.combat,
        episode_id=episode_id,
        player_id=player_id,
    )
    action = normalize_action(action, decision.state)
    if not any(action == row.action for row in decision.legal_actions):
        return _rejected(action, cursors)
    if state._replay is None:
        ancestor: SimState = state
        suffix: tuple[CombatAction, ...] = ()
        mint_before = card_base._next_instance_id
    else:
        ancestor, suffix = state._replay
        if state._mint_before is None:
            raise RuntimeError("paused replay is missing its instance cursor")
        mint_before = state._mint_before
    fork = _fork_and_apply(
        ancestor,
        suffix,
        action,
        player_id=player_id,
        mint_before=mint_before,
    )
    halt = _halt_of(fork)
    opened_choice = halt == "awaiting_choice"
    combat_over = halt == "combat_over"
    prompt = fork.pending_choice.prompt if opened_choice and fork.pending_choice is not None else None
    successor = _wrap_fork(
        fork,
        episode_id=episode_id,
        player_id=player_id,
        replay=(ancestor, suffix + (action,)),
        mint_before=mint_before,
    )
    return TransitionResult(
        action=action,
        status="applied",
        outcomes=(TransitionOutcome(probability=1.0, state=successor, halt=halt),),
        rejection=None,
        meta=TransitionMeta(
            deterministic=True,
            opened_choice=opened_choice,
            combat_over=combat_over,
            player_won=fork.player_won if combat_over else None,
            rng_before=cursors,
            rng_after=rng_cursors(fork),
            prompt=prompt,
        ),
    )
