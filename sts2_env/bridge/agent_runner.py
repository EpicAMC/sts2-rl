"""Agent runner: connects a combat agent to the real STS2 game.

Main loop:
  1. Connect to the game via TCP (bridge mod must be installed & running)
  2. Load ``MaskablePPOCombatAgent`` when ``--model-path`` is set
  3. Receive a combat state, ask the agent, and send the wire action
  4. Handle map, reward, shop, rest, and event phases with heuristics

Combat and in-combat card menus go through ``CombatAgent``. With no model the
runner plays at random and still answers a card menu with the first-card
heuristic. The bridge window can switch that agent with a ``set_combat_agent``
message. ``--legacy-combat`` keeps the encode / mask / decode loop and ignores
the menu.

Usage:
  python -m sts2_env.bridge.agent_runner --model-path models/combat_ppo.zip
  python -m sts2_env.bridge.agent_runner --port 9002
  python -m sts2_env.bridge.agent_runner --legacy-combat --model-path models/combat_ppo.zip
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from sts2_env.agents.actions import CombatAction
from sts2_env.agents.adapters import decision_from_bridge
from sts2_env.agents.adapters.bridge import to_client_payload
from sts2_env.agents.decision import CombatDecision
from sts2_env.agents.policies.heuristic import HeuristicCombatAgent
from sts2_env.agents.policies.random import RandomCombatAgent
from sts2_env.agents.protocol import CombatAgent
from sts2_env.agents.record import decision_to_dict
from sts2_env.agents.view import CombatView
from sts2_env.bridge.client import STS2GameClient
from sts2_env.bridge.protocol import (
    ActionType,
    BridgeAction,
    BridgeStateType,
    COMBAT_AGENT_DEFAULT,
    COMBAT_AGENT_MINIMUM_OVERBLOCK,
    COMBAT_AGENT_MINIMUM_UNDERBLOCK,
    COMBAT_AGENT_RANDOM,
    COMBAT_AGENT_TRAINED,
    MSG_TYPE_ERROR,
    MSG_TYPE_GAME_STATE,
    MSG_TYPE_PONG,
    MSG_TYPE_SET_COMBAT_AGENT,
    Phase,
)
from sts2_env.bridge.state_adapter import StateAdapter
from sts2_env.parity.bridge_replay import BridgeReplayRecorder

logger = logging.getLogger(__name__)

DEFAULT_CHOICE_INDEX = 0
CARD_REWARD_LARGE_DECK_SIZE = 30
REST_HP_RATIO_THRESHOLD = 0.5
TERMINAL_PHASES = frozenset({
    BridgeStateType.GAME_OVER,
    BridgeStateType.RUN_COMPLETE,
})

ROOM_PRIORITY_HEALTHY = (
    "boss",
    "elite",
    "monster",
    "event",
    "unknown",
    "treasure",
    "shop",
    "restsite",
)
ROOM_PRIORITY_LOW_HP = (
    "restsite",
    "shop",
    "treasure",
    "monster",
    "event",
    "unknown",
    "elite",
    "boss",
)
CARD_REWARD_TYPE_PRIORITY = ("power", "attack", "skill")
SHOP_PURCHASE_ACTION_PRIORITY = (
    "buy_relic",
    "buy_card",
    "buy_potion",
    "remove_card",
    "buy_item",
)
SHOP_LEAVE_ACTION = "leave_shop"
REWARD_PROCEED_ACTION = "proceed"
REWARD_PICK_ACTION = "pick_reward"
CARD_BUNDLE_PICK_ACTION = "pick_card_bundle"
CRYSTAL_SPHERE_CELL_ACTION = "divine_cell"
REST_HEAL_OPTION_ID = "heal"
REST_SMITH_OPTION_ID = "smith"
TREASURE_COLLECT_ACTION = "collect"
BOSS_RELIC_PICK_ACTION = "pick_relic"


def load_model(model_path: str) -> Any:
    """Load a trained MaskablePPO model for ``--legacy-combat``.

    That path always encodes with ``StateAdapter``, which is
    ``legacy_bridge`` / ``combat_v1``. A sidecar that names another encoder
    or action layout is refused. A raw zip with no sidecar still loads.
    The live combat path uses ``_load_combat_agent`` instead, and only when
    ``--model-path`` is set, so a no-model run does not import sb3.
    """
    from sts2_env.agents.adapters.integer import ACTION_LAYOUT_COMBAT_V1
    from sts2_env.agents.adapters.vector import ENCODER_LEGACY_BRIDGE
    from sts2_env.agents.checkpoint import read_checkpoint

    spec = read_checkpoint(model_path)
    if spec.encoder != ENCODER_LEGACY_BRIDGE or spec.action_layout != ACTION_LAYOUT_COMBAT_V1:
        raise ValueError(
            f"{model_path} is {spec.encoder}/{spec.action_layout}; "
            "--legacy-combat only runs legacy_bridge/combat_v1"
        )
    try:
        from sb3_contrib import MaskablePPO
    except ImportError:
        logger.error(
            "sb3-contrib is required. Install with: pip install sb3-contrib"
        )
        raise

    logger.info("Loading model from %s", model_path)
    model = MaskablePPO.load(model_path)
    logger.info("Model loaded successfully.")
    return model


def _load_combat_agent(model_path: str, *, deterministic: bool) -> CombatAgent:
    """Load a zip as ``MaskablePPOCombatAgent``. The sidecar selects the encoder."""

    from sts2_env.agents.policies.maskable_ppo import MaskablePPOCombatAgent

    logger.info("Loading combat agent from %s", model_path)
    agent = MaskablePPOCombatAgent.from_zip(model_path, deterministic=deterministic)
    logger.info("Combat agent loaded (%s / %s).", agent.encoder, agent.action_layout)
    return agent


class _NoModelCombatAgent:
    """Random legal plays. An open card menu stays on the first-card heuristic."""

    def __init__(self) -> None:
        self._random = RandomCombatAgent()
        self._choices = HeuristicCombatAgent()

    def act(self, decision: CombatDecision) -> CombatAction:
        if decision.state.choice is not None:
            return self._choices.act(decision)
        return self._random.act(decision)


class _CombatAgentChoice:
    """The combat agent selected by the bridge window.

    ``default`` restores the agent ``run_agent`` started with. ``trained``
    uses the zip from ``--model-path``. ``--legacy-combat`` leaves the encode
    path in place.
    """

    def __init__(
        self,
        startup: CombatAgent | None,
        startup_name: str,
        *,
        model_path: str | None,
        deterministic: bool,
        legacy: bool,
    ) -> None:
        self.agent = startup
        self.name = startup_name
        self._startup = startup
        self._startup_name = startup_name
        self._model_path = model_path
        self._deterministic = deterministic
        self._legacy = legacy
        self._trained = startup if startup_name == "maskable_ppo" else None

    def apply(self, choice: str) -> None:
        if self._legacy:
            if choice not in ("", COMBAT_AGENT_DEFAULT):
                logger.warning(
                    "Combat agent %s was ignored because --legacy-combat is set.",
                    choice,
                )
            return
        if choice in ("", COMBAT_AGENT_DEFAULT):
            self.agent = self._startup
            self.name = self._startup_name
            logger.info("Combat decisions use the runner default (%s).", self.name)
            return
        if choice == COMBAT_AGENT_RANDOM:
            self.agent = _NoModelCombatAgent()
            self.name = "random"
            logger.info("Combat decisions use RandomCombatAgent.")
            return
        if choice in (COMBAT_AGENT_MINIMUM_OVERBLOCK, COMBAT_AGENT_MINIMUM_UNDERBLOCK):
            agent = _load_block_agent(choice)
            if agent is None:
                return
            self.agent = agent
            self.name = choice
            logger.info("Combat decisions use %s.", choice)
            return
        if choice == COMBAT_AGENT_TRAINED:
            trained = self._trained_agent()
            if trained is None:
                logger.warning(
                    "Trained model was selected, but this runner was started without --model-path."
                )
                return
            self.agent = trained
            self.name = "maskable_ppo"
            logger.info("Combat decisions use the trained model.")
            return
        logger.warning("Unknown combat agent %r. Staying on %s.", choice, self.name)

    def _trained_agent(self) -> CombatAgent | None:
        if self._trained is not None:
            return self._trained
        if not self._model_path:
            return None
        self._trained = _load_combat_agent(
            self._model_path,
            deterministic=self._deterministic,
        )
        return self._trained


def _load_block_agent(choice: str) -> CombatAgent | None:
    """Build one of the greedy block agents. A missing package leaves the current agent."""

    try:
        if choice == COMBAT_AGENT_MINIMUM_OVERBLOCK:
            from agents.minimum_overblock_agent import MinimumOverblockAgent

            return MinimumOverblockAgent()
        from agents.minimum_underblock_agent import MinimumUnderblockAgent

        return MinimumUnderblockAgent()
    except ImportError:
        logger.warning("Could not import the %s combat agent.", choice)
        return None


class _DecisionLog:
    """One ``decision_to_dict`` object per line, beside the replay trace.

    The parity trace stays a ``BridgeReplayTrace``. This file is the sibling
    ``*.decisions.jsonl``.
    """

    def __init__(self, replay_path: str | Path) -> None:
        replay = Path(replay_path)
        replay.parent.mkdir(parents=True, exist_ok=True)
        self.path = replay.with_suffix(".decisions.jsonl")
        self.path.write_text("", encoding="utf-8")

    def append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    def rotate(self, replay_path: str | Path) -> None:
        """Copy the current run beside a harvested trace, then start a new file."""

        target = Path(replay_path).with_suffix(".decisions.jsonl")
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size:
            target.write_text(self.path.read_text(encoding="utf-8"), encoding="utf-8")
        self.path.write_text("", encoding="utf-8")


def _new_episode_id() -> str:
    return f"bridge-{uuid.uuid4().hex}"


def run_agent(
    model_path: str | None,
    host: str = "127.0.0.1",
    port: int = 9002,
    deterministic: bool = True,
    verbose: bool = False,
    record_replay_path: str | None = None,
    replay_factory: str | None = None,
    legacy_combat: bool = False,
) -> None:
    """Main agent loop.

    Connects to the game, loads the combat agent, and plays until
    disconnected or interrupted. ``legacy_combat`` keeps the previous
    observation, mask, and decode path.
    """
    agent: CombatAgent | None = None
    model = None
    adapter: StateAdapter | None = None
    agent_name = "maskable_ppo" if model_path else "random"
    if legacy_combat:
        model = load_model(model_path) if model_path else None
        adapter = StateAdapter()
        logger.info("Combat decisions use the legacy encode/mask/decode path.")
    elif model_path:
        agent = _load_combat_agent(model_path, deterministic=deterministic)
    else:
        agent = _NoModelCombatAgent()
        logger.info("Combat decisions use RandomCombatAgent.")
    combat_agents = _CombatAgentChoice(
        agent,
        agent_name,
        model_path=model_path,
        deterministic=deterministic,
        legacy=legacy_combat,
    )

    decision_log: _DecisionLog | None = None
    if record_replay_path is not None:
        Path(record_replay_path).parent.mkdir(parents=True, exist_ok=True)
        if not legacy_combat:
            decision_log = _DecisionLog(record_replay_path)
            logger.info("Recording combat decisions to %s", decision_log.path)

    logger.info("Connecting to STS2 at %s:%d...", host, port)

    with STS2GameClient(host=host, port=port) as raw_client:
        client: STS2GameClient | BridgeReplayRecorder
        if record_replay_path is not None:
            metadata = {
                "model_path": model_path,
                "host": host,
                "port": port,
            }
            if replay_factory is not None:
                metadata["scenario_factory"] = replay_factory
            client = BridgeReplayRecorder(raw_client, metadata=metadata)
            logger.info("Recording supported bridge states to %s", record_replay_path)
        else:
            client = raw_client
        logger.info("Connected. Starting agent loop.")

        step_count = 0
        combat_count = 0
        harvest_index = 0
        episode_id = _new_episode_id()
        decision_index = 0
        in_combat = False
        base_state: CombatView | None = None

        try:
            while True:
                try:
                    logger.info("Waiting for game state...")
                    state = client.receive_state()
                    logger.info("Received: type=%s", state.get("type", "?"))
                except TimeoutError:
                    logger.warning("Timeout waiting for state. Sending ping...")
                    if client.ping():
                        continue
                    else:
                        logger.error("Lost connection. Attempting reconnect...")
                        _reconnect_with_retry(client)
                        continue
                except ConnectionError:
                    logger.error("Connection lost. Attempting reconnect...")
                    _reconnect_with_retry(client)
                    continue

                msg_type = state.get("type", "")
                if msg_type == MSG_TYPE_SET_COMBAT_AGENT:
                    combat_agents.apply(str(state.get("agent") or ""))
                    continue
                phase = _phase_for_state(
                    state,
                    in_combat=in_combat,
                    legacy_combat=legacy_combat,
                )
                step_count += 1

                if verbose and step_count % 10 == 1:
                    logger.info("Step %d: type=%s phase=%s", step_count, msg_type, phase)

                if verbose and msg_type:
                    logger.debug("Received: type=%s keys=%s", msg_type, list(state.keys()))

                if phase == MSG_TYPE_PONG:
                    continue
                if phase in TERMINAL_PHASES:
                    logger.info("Run finished: %s", state.get("result", state.get("message", "unknown")))
                    if record_replay_path is not None and isinstance(client, BridgeReplayRecorder):
                        harvest_index += 1
                        harvest_path = Path(record_replay_path)
                        per_run_path = harvest_path.with_name(
                            f"{harvest_path.stem}_run{harvest_index:03d}{harvest_path.suffix}"
                        )
                        client.save(per_run_path)
                        logger.info("Saved per-run trace to %s; waiting for next run", per_run_path)
                        # The mod returns to the main menu and starts the next
                        # seeded run automatically; start a fresh trace for it.
                        client.reset_trace()
                        if decision_log is not None:
                            decision_log.rotate(per_run_path)
                    episode_id = _new_episode_id()
                    decision_index = 0
                    in_combat = False
                    base_state = None
                    continue
                if phase == MSG_TYPE_ERROR:
                    logger.warning("Game error: %s", state.get("message", ""))
                    continue

                if phase in Phase.NON_COMBAT_PHASES:
                    in_combat = False
                    base_state = None

                if phase in Phase.COMBAT_PHASES:
                    if legacy_combat:
                        if adapter is None:
                            raise RuntimeError("legacy combat requires a state adapter")
                        _run_combat_legacy(
                            client,
                            state,
                            model,
                            adapter,
                            deterministic=deterministic,
                            verbose=verbose,
                        )
                        in_combat = True
                    else:
                        if combat_agents.agent is None:
                            raise RuntimeError("combat agent was not loaded")
                        view = _run_combat_agent(
                            client,
                            state,
                            combat_agents.agent,
                            episode_id=episode_id,
                            base_state=base_state,
                            decision_index=decision_index,
                            agent_name=combat_agents.name,
                            verbose=verbose,
                            decision_log=decision_log,
                        )
                        decision_index += 1
                        if msg_type != BridgeStateType.CARD_SELECT:
                            base_state = view
                            in_combat = True

                elif phase == Phase.MAP_SELECT:
                    choice = _pick_map_node(state)
                    if verbose:
                        logger.info("MAP: choosing node %d", choice)
                    client.choose(choice)

                elif phase == Phase.CARD_REWARD:
                    if msg_type == BridgeStateType.CARD_BUNDLE:
                        choice = _pick_card_bundle_index(state)
                        if verbose:
                            logger.info("CARD_BUNDLE: choosing bundle %s", choice)
                        client.choose(choice)
                    elif msg_type == BridgeStateType.CARD_SELECT:
                        indexes = _pick_card_select_indexes(state)
                        if verbose:
                            logger.info("CARD_SELECT: choosing indexes %s", indexes)
                        if not indexes:
                            client.skip()
                        elif len(indexes) == 1:
                            client.choose(indexes[0])
                        else:
                            client.choose_many(indexes)
                    else:
                        choice = (
                            _pick_reward_screen_option(state)
                            if msg_type == BridgeStateType.REWARD_SCREEN
                            else _pick_card_reward_index(state)
                        )
                        if verbose:
                            logger.info("CARD_REWARD: choosing option %s", choice)
                        _send_choice_or_skip(client, choice)

                elif phase == Phase.REST:
                    choice = _pick_rest_option(state)
                    if verbose:
                        logger.info("REST: choosing option %d", choice)
                    client.choose(choice)

                elif phase == Phase.SHOP:
                    choice = _pick_shop_option(state)
                    if verbose:
                        logger.info("SHOP: choosing option %d", choice)
                    client.choose(choice)

                elif phase == Phase.EVENT:
                    choice = (
                        _pick_crystal_sphere_option(state)
                        if msg_type == BridgeStateType.CRYSTAL_SPHERE
                        else _pick_event_option(state)
                    )
                    if verbose:
                        logger.info("EVENT: choosing option %d", choice)
                    client.choose(choice)

                elif phase == Phase.TREASURE:
                    choice = _pick_treasure_option(state)
                    if verbose:
                        logger.info("TREASURE: choosing option %d", choice)
                    client.choose(choice)

                elif phase == Phase.BOSS_RELIC:
                    choice = _pick_boss_relic_option(state)
                    if verbose:
                        logger.info("BOSS_RELIC: choosing option %d", choice)
                    client.choose(choice)

                elif phase == Phase.COMBAT_WAITING:
                    # Game is processing enemy turn / animations — just wait
                    pass

                else:
                    logger.debug("Unknown phase '%s', waiting...", phase)

                # Log progress periodically
                if step_count % 100 == 0:
                    logger.info("Step %d, combats seen: %d", step_count, combat_count)

                # Periodic trace checkpoint so a hard kill still leaves a
                # usable recording.
                if (
                    record_replay_path is not None
                    and isinstance(client, BridgeReplayRecorder)
                    and step_count % 50 == 0
                ):
                    client.save(record_replay_path)
        except KeyboardInterrupt:
            logger.info("Interrupted. Saving the recording.")
        finally:
            if isinstance(client, BridgeReplayRecorder):
                saved_path = client.save(record_replay_path)
                logger.info("Saved bridge replay trace to %s", saved_path)
                if decision_log is not None:
                    logger.info("Saved combat decisions to %s", decision_log.path)


# ----------------------------------------------------------------
# Heuristic decision functions for non-combat phases
# ----------------------------------------------------------------


def _run_combat_legacy(
    client: Any,
    state: dict[str, Any],
    model: Any,
    adapter: StateAdapter,
    *,
    deterministic: bool,
    verbose: bool,
) -> None:
    """Today's encode / mask / predict / decode path. Selected by ``--legacy-combat``."""

    obs = adapter.encode_observation(state)
    mask = adapter.compute_action_mask(state)
    if mask.sum() == 0:
        logger.warning("No valid actions! Defaulting to END_TURN.")
        client.end_turn()
        return

    if model is not None:
        action, _states = model.predict(
            obs,
            action_masks=mask,
            deterministic=deterministic,
        )
        action_int = int(action)
    else:
        valid_actions = np.where(mask)[0]
        action_int = int(np.random.choice(valid_actions))

    decoded = adapter.decode_action(action_int, state)
    if verbose:
        _log_combat_action(state, action_int, decoded)

    if decoded["type"] == ActionType.END_TURN:
        client.end_turn()
    elif decoded.get("out_of_hand"):
        client.use_potion(
            decoded.get("slot", decoded.get("potion_slot", -1)),
            decoded.get("target_index", -1),
        )
    else:
        client.play_card(
            decoded["card_index"],
            decoded.get("target_index", -1),
        )


def _run_combat_agent(
    client: Any,
    state: dict[str, Any],
    agent: CombatAgent,
    *,
    episode_id: str,
    base_state: CombatView | None,
    decision_index: int,
    agent_name: str | None,
    verbose: bool,
    decision_log: _DecisionLog | None,
) -> CombatView:
    """Build a bridge decision, ask the agent, and send the wire dict.

    A ``card_select`` uses ``base_state`` when the fight was already seen.
    A bare menu leaves that argument ``None`` and the adapter fills the
    placeholder creature.
    """

    menu_base = base_state if state.get("type") == BridgeStateType.CARD_SELECT else None
    decision = decision_from_bridge(state, episode_id=episode_id, base_state=menu_base)
    if not decision.legal_actions:
        if decision.state.choice is not None:
            client.skip()
        else:
            logger.warning("No legal combat actions. Ending the turn.")
            client.end_turn()
        return decision.state

    chosen = agent.act(decision)
    wire = to_client_payload(decision.state, chosen)
    if verbose:
        logger.info("COMBAT -> %s", wire)
    _send_wire(client, wire)
    if decision_log is not None:
        decision_log.append(
            decision_to_dict(
                decision,
                chosen=chosen,
                decision_index=decision_index,
                agent=agent_name,
            )
        )
    return decision.state


def _send_wire(client: Any, wire: dict[str, Any]) -> None:
    """Call the client method the wire dict already names."""

    action = wire.get("action")
    if action == BridgeAction.END_TURN:
        client.end_turn()
    elif action == BridgeAction.PLAY:
        client.play_card(int(wire["card_index"]), int(wire.get("target_index", -1)))
    elif action == BridgeAction.POTION:
        client.use_potion(int(wire["slot"]), int(wire.get("target_index", -1)))
    elif action == BridgeAction.CHOOSE:
        if "indexes" in wire:
            client.choose_many([int(index) for index in wire["indexes"]])
        else:
            client.choose(int(wire["index"]))
    elif action == BridgeAction.SKIP:
        client.skip()
    else:
        raise ValueError(f"unsupported combat wire action {action!r}")


def _phase_for_state(
    state: dict[str, Any],
    *,
    in_combat: bool = False,
    legacy_combat: bool = False,
) -> str:
    """Map a bridge message to a phase.

    An in-combat ``card_select`` joins the combat agent. Reward screens,
    bundles, and ``card_reward`` stay on the reward heuristic. ``--legacy-combat``
    keeps every ``card_select`` on that heuristic.
    """

    msg_type = state.get("type", "")
    if msg_type == BridgeStateType.CARD_SELECT and in_combat and not legacy_combat:
        return Phase.COMBAT_PLAY
    return {
        BridgeStateType.COMBAT_ACTION: Phase.COMBAT_PLAY,
        MSG_TYPE_GAME_STATE: state.get("phase", Phase.UNKNOWN),
        BridgeStateType.MAP_SELECT: Phase.MAP_SELECT,
        BridgeStateType.REWARD_SCREEN: Phase.CARD_REWARD,
        BridgeStateType.CARD_BUNDLE: Phase.CARD_REWARD,
        BridgeStateType.CARD_REWARD: Phase.CARD_REWARD,
        BridgeStateType.CARD_SELECT: Phase.CARD_REWARD,
        BridgeStateType.REST_SITE: Phase.REST,
        BridgeStateType.SHOP: Phase.SHOP,
        BridgeStateType.CRYSTAL_SPHERE: Phase.EVENT,
        BridgeStateType.EVENT: Phase.EVENT,
        BridgeStateType.TREASURE: Phase.TREASURE,
        BridgeStateType.BOSS_RELIC: Phase.BOSS_RELIC,
        BridgeStateType.GAME_OVER: BridgeStateType.GAME_OVER,
        BridgeStateType.RUN_COMPLETE: BridgeStateType.RUN_COMPLETE,
        MSG_TYPE_PONG: MSG_TYPE_PONG,
        MSG_TYPE_ERROR: MSG_TYPE_ERROR,
    }.get(msg_type, state.get("phase", Phase.UNKNOWN))


def _pick_map_node(state: dict[str, Any]) -> int:
    """Choose a reachable map node from the bridge state's node list."""
    nodes = list(state.get("nodes", []))
    if not nodes:
        return DEFAULT_CHOICE_INDEX
    hp_ratio = _read_hp_ratio(state)
    priority = (
        ROOM_PRIORITY_LOW_HP
        if hp_ratio is not None and hp_ratio < REST_HP_RATIO_THRESHOLD
        else ROOM_PRIORITY_HEALTHY
    )
    for room_type in priority:
        for fallback_index, node in enumerate(nodes):
            if _canonical_text(node.get("type")) == room_type:
                return _read_index(node, fallback_index)
    return _read_index(nodes[0], DEFAULT_CHOICE_INDEX)


def _pick_card_select_indexes(state: dict[str, Any]) -> list[int]:
    """Choose required card indexes for upgrade/transform/select screens."""
    cards = list(state.get("cards", []))
    min_select = max(int(state.get("min_select", 1)), 0)
    max_select = max(int(state.get("max_select", min_select)), 0)
    if not cards or max_select == 0 or min_select == 0:
        return []
    count = min(min_select, max_select, len(cards))
    return [_read_index(card, fallback) for fallback, card in enumerate(cards[:count])]


def _pick_card_reward_index(state: dict[str, Any]) -> int | None:
    """Choose a card reward, or return None when skipping is the best action."""
    cards = list(state.get("cards", []))
    can_skip = bool(state.get("can_skip", False))
    if not cards:
        return None if can_skip else DEFAULT_CHOICE_INDEX
    if can_skip and _read_deck_size(state) > CARD_REWARD_LARGE_DECK_SIZE:
        return None
    for card_type in CARD_REWARD_TYPE_PRIORITY:
        for fallback_index, card in enumerate(cards):
            if _canonical_text(card.get("type")) == card_type:
                return _read_index(card, fallback_index)
    return _read_index(cards[0], DEFAULT_CHOICE_INDEX)


def _pick_reward_screen_option(state: dict[str, Any]) -> int:
    options = _enabled_options(state)
    if not options:
        return DEFAULT_CHOICE_INDEX
    option = _first_matching_option(options, actions=(REWARD_PICK_ACTION,))
    if option is not None:
        return _read_index(option, DEFAULT_CHOICE_INDEX)
    option = _first_matching_option(options, actions=(REWARD_PROCEED_ACTION,)) or options[0]
    return _read_index(option, DEFAULT_CHOICE_INDEX)


def _pick_card_bundle_index(state: dict[str, Any]) -> int:
    bundles = [
        bundle
        for bundle in state.get("bundles", [])
        if bool(bundle.get("enabled", True))
    ]
    if not bundles:
        return DEFAULT_CHOICE_INDEX
    option = _first_matching_option(bundles, actions=(CARD_BUNDLE_PICK_ACTION,))
    if option is None:
        option = bundles[0]
    return _read_index(option, DEFAULT_CHOICE_INDEX)


def _pick_rest_option(state: dict[str, Any]) -> int:
    """Choose a rest-site option by option identity, not display order."""
    options = _enabled_options(state)
    if not options:
        return DEFAULT_CHOICE_INDEX
    hp_ratio = _read_hp_ratio(state)
    preferred = (
        REST_HEAL_OPTION_ID
        if hp_ratio is not None and hp_ratio < REST_HP_RATIO_THRESHOLD
        else REST_SMITH_OPTION_ID
    )
    option = _first_matching_option(options, option_ids=(preferred,))
    if option is None and preferred == REST_SMITH_OPTION_ID:
        option = _first_matching_option(options, option_ids=(REST_HEAL_OPTION_ID,))
    if option is None:
        option = options[0]
    return _read_index(option, DEFAULT_CHOICE_INDEX)


def _pick_shop_option(state: dict[str, Any]) -> int:
    """Buy an enabled shop item when one exists; leave when only exit remains."""
    options = _enabled_options(state)
    if not options:
        return DEFAULT_CHOICE_INDEX
    for action in SHOP_PURCHASE_ACTION_PRIORITY:
        option = _first_matching_option(options, actions=(action,))
        if option is not None:
            return _read_index(option, DEFAULT_CHOICE_INDEX)
    option = _first_matching_option(options, actions=(SHOP_LEAVE_ACTION,)) or options[0]
    return _read_index(option, DEFAULT_CHOICE_INDEX)


def _pick_event_option(state: dict[str, Any]) -> int:
    """Choose the first enabled event option."""
    options = _enabled_options(state)
    if not options:
        return DEFAULT_CHOICE_INDEX
    return _read_index(options[0], DEFAULT_CHOICE_INDEX)


def _pick_crystal_sphere_option(state: dict[str, Any]) -> int:
    options = _enabled_options(state)
    if not options:
        return DEFAULT_CHOICE_INDEX
    option = _first_matching_option(options, actions=(CRYSTAL_SPHERE_CELL_ACTION,))
    if option is not None:
        return _read_index(option, DEFAULT_CHOICE_INDEX)
    option = _first_matching_option(options, actions=(REWARD_PROCEED_ACTION,)) or options[0]
    return _read_index(option, DEFAULT_CHOICE_INDEX)


def _pick_treasure_option(state: dict[str, Any]) -> int:
    option = _first_matching_option(
        _enabled_options(state),
        actions=(TREASURE_COLLECT_ACTION,),
    )
    return _read_index(option, DEFAULT_CHOICE_INDEX) if option is not None else DEFAULT_CHOICE_INDEX


def _pick_boss_relic_option(state: dict[str, Any]) -> int:
    option = _first_matching_option(
        _enabled_options(state),
        actions=(BOSS_RELIC_PICK_ACTION,),
    )
    return _read_index(option, DEFAULT_CHOICE_INDEX) if option is not None else DEFAULT_CHOICE_INDEX


def _send_choice_or_skip(client: Any, choice_index: int | None) -> None:
    if choice_index is None:
        client.skip()
    else:
        client.choose(choice_index)


def _enabled_options(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        option
        for option in state.get("options", [])
        if bool(option.get("enabled", True))
    ]


def _first_matching_option(
    options: list[dict[str, Any]],
    *,
    option_ids: tuple[str, ...] = (),
    actions: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    option_id_set = {_canonical_text(value) for value in option_ids}
    action_set = {_canonical_text(value) for value in actions}
    for option in options:
        if option_id_set and _canonical_text(option.get("id")) in option_id_set:
            return option
        if action_set and _canonical_text(option.get("action")) in action_set:
            return option
    return None


def _read_deck_size(state: dict[str, Any]) -> int:
    run_state = state.get("run_state", {})
    if isinstance(run_state, dict):
        deck = run_state.get("deck")
        if isinstance(deck, list):
            return len(deck)
    return int(state.get("deck_size", 0) or 0)


def _read_hp_ratio(state: dict[str, Any]) -> float | None:
    for container in _candidate_player_containers(state):
        hp, max_hp = _read_hp_pair(container)
        if hp is not None and max_hp and max_hp > 0:
            return hp / max_hp
    return None


def _candidate_player_containers(state: dict[str, Any]) -> list[dict[str, Any]]:
    containers: list[dict[str, Any]] = []
    for key in ("player", "run_state", "combat_state"):
        value = state.get(key)
        if isinstance(value, dict):
            if isinstance(value.get("player"), dict):
                containers.append(value["player"])
            containers.append(value)
    containers.append(state)
    return containers


def _read_hp_pair(container: dict[str, Any]) -> tuple[int | None, int | None]:
    hp_value = container.get("hp")
    if isinstance(hp_value, str) and "/" in hp_value:
        hp_text, max_hp_text = hp_value.split("/", 1)
        return _optional_int(hp_text), _optional_int(max_hp_text)
    return _optional_int(hp_value), _optional_int(container.get("max_hp"))


def _read_index(option: dict[str, Any], fallback: int) -> int:
    value = _optional_int(option.get("index"))
    return fallback if value is None else value


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _canonical_text(value: Any) -> str:
    return str(value or "").replace("_", "").replace(" ", "").casefold()


# ----------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------


def _reconnect_with_retry(
    client: STS2GameClient, max_retries: int = 10, delay: float = 3.0
) -> None:
    """Attempt to reconnect to the game server with retries.

    Args:
        client: The game client to reconnect.
        max_retries: Maximum reconnection attempts.
        delay: Seconds between attempts.
    """
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Reconnect attempt %d/%d...", attempt, max_retries)
            client.reconnect()
            logger.info("Reconnected successfully.")
            return
        except ConnectionError:
            if attempt < max_retries:
                time.sleep(delay)
            else:
                logger.error("Failed to reconnect after %d attempts. Exiting.", max_retries)
                sys.exit(1)


def _log_combat_action(
    state: dict[str, Any], action_int: int, decoded: dict[str, Any]
) -> None:
    """Log a combat action with context for debugging."""
    combat = state.get("combat_state") or state
    player = combat.get("player", {})
    hand = combat.get("hand", [])
    enemies = combat.get("enemies", [])

    if decoded["type"] == ActionType.END_TURN:
        logger.info(
            "COMBAT [HP:%d/%d E:%d] -> END_TURN (round %d)",
            player.get("hp", 0),
            player.get("max_hp", 0),
            player.get("energy", 0),
            combat.get("round", 0),
        )
    elif decoded["type"] == ActionType.POTION or decoded.get("out_of_hand"):
        slot = decoded.get("slot", decoded.get("potion_slot", -1))
        ti = decoded.get("target_index", -1)
        potions = combat.get("potions", [])
        potion_name = "?"
        for potion in potions:
            if int(potion.get("slot", -1)) == slot:
                potion_name = potion.get("id", "?")
                break
        target_name = enemies[ti].get("id", "?") if 0 <= ti < len(enemies) else "N/A"
        logger.info(
            "COMBAT [HP:%d/%d E:%d] -> POTION %s (slot=%d) -> %s (idx=%d)",
            player.get("hp", 0),
            player.get("max_hp", 0),
            player.get("energy", 0),
            potion_name,
            slot,
            target_name,
            ti,
        )
    else:
        ci = decoded.get("card_index", -1)
        ti = decoded.get("target_index", -1)
        card_name = hand[ci].get("id", "?") if ci < len(hand) else "?"
        target_name = enemies[ti].get("id", "?") if 0 <= ti < len(enemies) else "N/A"
        logger.info(
            "COMBAT [HP:%d/%d E:%d] -> PLAY %s (idx=%d) -> %s (idx=%d)",
            player.get("hp", 0),
            player.get("max_hp", 0),
            player.get("energy", 0),
            card_name, ci,
            target_name, ti,
        )


# ----------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------


def main() -> None:
    """CLI entry point for the agent runner."""
    parser = argparse.ArgumentParser(
        description="Run a trained RL agent on the real STS2 game.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to the trained MaskablePPO model (.zip file). If omitted, uses random valid actions.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bridge server hostname.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9002,
        help="Bridge server port.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic action selection (no exploration).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        default=False,
        help="Use stochastic action selection (for diversity).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Log every action taken.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )
    parser.add_argument(
        "--record-replay",
        default=None,
        help="Optional path to save a bridge replay trace JSON while the agent runs.",
    )
    parser.add_argument(
        "--replay-factory",
        default=None,
        help="Optional module:function factory to store in replay metadata for later comparison.",
    )
    parser.add_argument(
        "--legacy-combat",
        action="store_true",
        default=False,
        help=(
            "Decide combat with encode_observation, compute_action_mask, and "
            "decode_action. The default path uses the combat agent."
        ),
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    deterministic = not args.stochastic

    run_agent(
        model_path=args.model_path,
        host=args.host,
        port=args.port,
        deterministic=deterministic,
        verbose=args.verbose,
        record_replay_path=args.record_replay,
        replay_factory=args.replay_factory,
        legacy_combat=args.legacy_combat,
    )


if __name__ == "__main__":
    main()
