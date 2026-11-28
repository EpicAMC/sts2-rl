"""STS2 Combat Gymnasium Environment."""

from __future__ import annotations

import logging

import gymnasium
import numpy as np
from gymnasium import spaces

from sts2_env.agents.adapters import apply, decision_from_combat
from sts2_env.agents.adapters.integer import action_from_index
from sts2_env.cards.base import reset_instance_counter
from sts2_env.characters.all import create_starting_deck, get_character
from sts2_env.core.combat import CombatState
from sts2_env.core.constants import ACTION_END_TURN, ACTION_SPACE_SIZE
from sts2_env.encounters.act1 import ALL_ACT1_ENCOUNTERS, EncounterSetup
from sts2_env.core.rng import INT_MAX_EXCLUSIVE, Rng
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    get_action_mask,
    is_potion_action,
)
from sts2_env.gym_env.observation import OBS_SIZE
from sts2_env.gym_env.reward import compute_reward

logger = logging.getLogger(__name__)


def encode_gym_combat(combat: CombatState, *, player_id: int | None = None) -> np.ndarray:
    """``combat_view_v1`` vector for one simulator fight.

    The combat env leaves ``player_id`` unset, which is the same call ``step``
    uses. The run env passes the selected combat player. ``encode_observation``
    remains for callers that still want the old channels: missing damage and
    block are 0 there, and a negative cost is clamped.
    """

    # Imported here so ``gym_env`` can load while ``vector`` is still importing
    # ``observation``. A module-level import of ``encode_view`` cycles.
    from sts2_env.agents.adapters.vector import encode_view

    return encode_view(decision_from_combat(combat, player_id=player_id).state)


class STS2CombatEnv(gymnasium.Env):
    """Gymnasium environment for a single STS2 combat encounter.

    Observation: flat float32 vector encoding player state, hand, piles, enemies.
    Action: fixed discrete combat action space including cards, end turn, and potions.

    ``character_id`` selects the starter deck, hit points, and starter relic.
    ``ascension_level`` is stored on the combat so Act 1 encounters use that
    level's monster numbers, and the combat-facing run modifiers are applied:
    less gold at 3+, one fewer potion slot at 4+, and Ascender's Bane at 5+.
    The default remains Ironclad at ascension 0.

    Episode end contract (Gymnasium termination convention): once ``step()``
    returns ``terminated=True`` or ``truncated=True`` the episode is over and
    the underlying combat is frozen -- no further internal state advances.
    Any ``step()`` call after the episode ended raises
    :class:`gymnasium.error.ClosedEnvironmentError`; ``reset()`` starts a new
    episode and clears the flag.  Truncation (``turn_count > max_turns``) is
    reported exclusively through ``truncated`` and keeps ``terminated``
    untouched, preserving the Gymnasium terminated/truncated separation.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        encounter_pool: list[EncounterSetup] | None = None,
        player_hp: int | None = None,
        player_max_hp: int | None = None,
        max_turns: int = 200,
        render_mode: str | None = None,
        character_id: str = "Ironclad",
        ascension_level: int = 0,
    ):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0, high=10.0, shape=(OBS_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self.encounter_pool = encounter_pool or ALL_ACT1_ENCOUNTERS
        character = get_character(character_id)
        self.character_id = character.character_id
        self.ascension_level = ascension_level
        self.player_hp = character.starting_hp if player_hp is None else player_hp
        self.player_max_hp = character.starting_hp if player_max_hp is None else player_max_hp
        self.max_turns = max_turns
        self.render_mode = render_mode

        self.combat: CombatState | None = None
        #: Set when the episode ends (terminated or truncated). While set,
        #: step() raises ClosedEnvironmentError and the internal combat is frozen.
        self._episode_ended = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._episode_ended = False
        reset_instance_counter()

        rng_seed = int(self.np_random.integers(0, INT_MAX_EXCLUSIVE))
        rng = Rng(rng_seed)

        deck, relics, gold, max_potion_slots = self._starting_loadout()
        self.combat = CombatState(
            player_hp=self.player_hp,
            player_max_hp=self.player_max_hp,
            deck=deck,
            rng_seed=rng_seed,
            relics=relics,
            gold=gold,
            character_id=self.character_id,
            max_potion_slots=max_potion_slots,
            ascension_level=self.ascension_level,
        )

        # Setup encounter
        encounter_idx = int(self.np_random.integers(0, len(self.encounter_pool)))
        encounter_setup = self.encounter_pool[encounter_idx]
        encounter_setup(self.combat, rng)

        # Start combat
        self.combat.start_combat()

        obs = encode_gym_combat(self.combat)
        info = {
            "action_mask": get_action_mask(self.combat),
            "character_id": self.character_id,
            "ascension_level": self.ascension_level,
        }
        return obs, info

    def _starting_loadout(self) -> tuple[list, list, int, int]:
        """Starter deck, relic, gold, and potion slots for this character.

        Mirrors the combat-facing pieces of ``RunState._apply_ascension_effects``:
        A3 reduces starting gold, A4 removes a potion slot, and A5 adds
        Ascender's Bane. Monster numbers come from ``CombatState.ascension_level``.
        """
        character = get_character(self.character_id)
        deck = create_starting_deck(character.character_id)
        if self.ascension_level >= 5:
            from sts2_env.cards.status import make_ascenders_bane

            deck.append(make_ascenders_bane())
        gold = character.starting_gold
        if self.ascension_level >= 3:
            gold = round(gold * 0.75)
        max_potion_slots = 2 if self.ascension_level >= 4 else 3
        return deck, [character.starting_relic], gold, max_potion_slots

    def step(self, action: int):
        if self._episode_ended:
            raise gymnasium.error.ClosedEnvironmentError(
                "STS2CombatEnv episode has ended (terminated or truncated); "
                "call reset() before stepping again."
            )
        assert self.combat is not None, "Must call reset() first"

        prev_hp = self.combat.player.current_hp
        self._apply_action(int(action))

        obs = encode_gym_combat(self.combat)
        reward = compute_reward(self.combat, prev_hp)
        terminated = self.combat.is_over
        # Gymnasium TimeLimit convention: truncation is reported through
        # ``truncated`` only, keeping it mutually exclusive with ``terminated``.
        truncated = not terminated and self.combat.turn_count > self.max_turns
        if terminated or truncated:
            # Freeze the episode: the combat above stops advancing here (this
            # final observation is returned as-is) and any later step() call
            # is rejected by the _episode_ended guard.
            self._episode_ended = True
        info = {
            "action_mask": get_action_mask(self.combat),
            "character_id": self.character_id,
            "ascension_level": self.ascension_level,
        }

        return obs, reward, terminated, truncated, info

    def _apply_action(self, action: int) -> None:
        """Map one gym integer through a combat decision and apply it.

        An integer with no legal row does nothing. :meth:`_step_legacy` remains
        the rollback for this dispatch.
        """

        assert self.combat is not None
        decision = decision_from_combat(self.combat)
        chosen = action_from_index(action, decision)
        if chosen is None:
            return
        apply(self.combat, chosen)

    def _step_legacy(self, action: int) -> None:
        """Previous ``step`` dispatch. Rollback calls this instead of ``_apply_action``."""

        assert self.combat is not None
        if self.combat.pending_choice is not None:
            if action == ACTION_END_TURN:
                self.combat.resolve_pending_choice(None)
            else:
                self.combat.resolve_pending_choice(action - 1)
            return
        if action == ACTION_END_TURN:
            self.combat.end_player_turn()
        elif is_potion_action(action):
            slot_idx, target_idx = action_to_potion_and_target(action)
            success = (
                slot_idx is not None
                and self.combat.use_potion(slot_idx, target_index=target_idx)
            )
            if not success:
                logger.debug("Ignored invalid potion action %d", action)
        else:
            hand_idx, target_idx = action_to_card_and_target(action)
            success = hand_idx is not None and self.combat.play_card(hand_idx, target_idx)
            if not success:
                logger.debug("Ignored invalid card action %d", action)

    def action_masks(self) -> np.ndarray:
        """Return ``mask_from_legal`` for the open fight.

        ``get_action_mask`` is that projection. A finished episode still
        unmasks index 0 so a sampler has one legal integer.
        """
        if self.combat is None or self._episode_ended:
            mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
            mask[0] = 1
            return mask
        return get_action_mask(self.combat)

    def render(self):
        if self.render_mode == "ansi" and self.combat is not None:
            return str(self.combat)
        return None
