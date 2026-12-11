"""Live combat branch of agent_runner, driven by payloads instead of a socket."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from sts2_env.agents.actions import EndTurn, PlayCard
from sts2_env.agents.policies.maskable_ppo import MaskablePPOCombatAgent
from sts2_env.agents.record import decision_from_dict
from agents.minimum_overblock_agent import MinimumOverblockAgent
from agents.minimum_underblock_agent import MinimumUnderblockAgent
from sts2_env.bridge.agent_runner import (
    _CombatAgentChoice,
    _DecisionLog,
    _NoModelCombatAgent,
    _phase_for_state,
    _run_combat_agent,
    _run_combat_legacy,
    run_agent,
)
from sts2_env.bridge.protocol import BridgeStateType, Phase
from sts2_env.bridge.state_adapter import StateAdapter


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def play_card(self, card_index: int, target_index: int = -1) -> None:
        self.calls.append(("play_card", int(card_index), int(target_index)))

    def end_turn(self) -> None:
        self.calls.append(("end_turn",))

    def use_potion(self, slot: int, target_index: int = -1) -> None:
        self.calls.append(("use_potion", int(slot), int(target_index)))

    def choose(self, index: int) -> None:
        self.calls.append(("choose", int(index)))

    def choose_many(self, indexes: list[int]) -> None:
        self.calls.append(("choose_many", [int(index) for index in indexes]))

    def skip(self) -> None:
        self.calls.append(("skip",))


class _FixedIndex:
    def __init__(self, index: int) -> None:
        self.index = index
        self.predict_calls = 0

    def predict(self, obs, action_masks, deterministic):
        self.predict_calls += 1
        return np.array(self.index), None


class _Boom:
    def predict(self, *_args, **_kwargs):
        raise AssertionError("predict should not see a card menu")


class _EndTurn:
    def act(self, decision):
        return EndTurn()


def _combat_payload() -> dict:
    return {
        "type": "combat_action",
        "player": {
            "hp": 70,
            "max_hp": 70,
            "block": 0,
            "energy": 3,
            "max_energy": 3,
        },
        "hand": [
            {
                "id": "DEFEND_SILENT",
                "cost": 1,
                "type": "Skill",
                "target": "Self",
                "playable": True,
            },
            {
                "id": "STRIKE_IRONCLAD",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
                "base_damage": 6,
            },
            {
                "id": "STRIKE_IRONCLAD",
                "cost": 1,
                "type": "Attack",
                "target": "AnyEnemy",
                "playable": True,
                "base_damage": 6,
            },
            {
                "id": "ASCENDERS_BANE",
                "cost": -1,
                "type": "Curse",
                "target": "None",
                "playable": False,
            },
        ],
        "enemies": [
            {
                "id": "JAW_WORM",
                "hp": 40,
                "max_hp": 40,
                "block": 0,
                "is_alive": True,
                "intent": "ATTACK",
            },
        ],
        "potions": [
            {"slot": 0, "id": "BlockPotion", "usage": "CombatOnly", "target": "Self", "can_use": True},
            {
                "slot": 1,
                "id": "FirePotion",
                "usage": "AnyTime",
                "target": "AnyEnemy",
                "requires_target": True,
                "can_use": True,
            },
        ],
        "round": 1,
    }


def _card_select_payload() -> dict:
    return {
        "type": "card_select",
        "cards": [
            {"id": "STRIKE_IRONCLAD", "type": "Attack"},
            {"id": "DEFEND_SILENT", "type": "Skill"},
            {"id": "STRIKE_IRONCLAD", "type": "Attack"},
        ],
        "min_select": 2,
        "max_select": 2,
        "prompt": "Discard",
    }


def _act(client, state, agent, **kwargs):
    return _run_combat_agent(
        client,
        state,
        agent,
        episode_id=kwargs.get("episode_id", "bridge-test"),
        base_state=kwargs.get("base_state"),
        decision_index=kwargs.get("decision_index", 0),
        agent_name=kwargs.get("agent_name", "test"),
        verbose=False,
        decision_log=kwargs.get("decision_log"),
    )


def test_combat_action_payload_matches_the_legacy_client_call() -> None:
    payload = _combat_payload()
    adapter = StateAdapter()
    mask = adapter.compute_action_mask(payload)
    indexes = [int(index) for index in np.where(mask)[0]]
    assert indexes

    kinds: set[str] = set()
    for index in indexes:
        legacy = _RecordingClient()
        _run_combat_legacy(
            legacy,
            payload,
            _FixedIndex(index),
            adapter,
            deterministic=True,
            verbose=False,
        )
        fresh = _RecordingClient()
        _act(fresh, payload, MaskablePPOCombatAgent(_FixedIndex(index), deterministic=True))
        assert fresh.calls == legacy.calls
        assert len(fresh.calls) == 1
        kinds.add(fresh.calls[0][0])

    assert {"end_turn", "play_card", "use_potion"} <= kinds


def test_duplicate_type_id_wires_the_minted_hand_index() -> None:
    payload = _combat_payload()

    class _SecondStrike:
        def act(self, decision):
            first, second = decision.state.hand[1], decision.state.hand[2]
            assert first.type_id == second.type_id == "STRIKE_IRONCLAD"
            assert first.ref != second.ref
            return PlayCard(card_ref=second.ref, target_ref=decision.state.enemies[0].ref)

    client = _RecordingClient()
    _act(client, payload, _SecondStrike())
    assert client.calls == [("play_card", 2, 0)]


def test_card_select_min_select_two_emits_choose_indexes() -> None:
    client = _RecordingClient()
    view = _act(client, _card_select_payload(), _NoModelCombatAgent())
    assert client.calls == [("choose_many", [0, 1])]
    assert view.player.hp == 0
    assert view.player.max_hp == 0
    assert view.player.is_alive is False


def test_card_select_does_not_call_predict() -> None:
    client = _RecordingClient()
    _act(client, _card_select_payload(), MaskablePPOCombatAgent(_Boom()))
    assert client.calls == [("choose_many", [0, 1])]


def test_card_select_keeps_the_previous_combat_snapshot() -> None:
    client = _RecordingClient()
    fight = _act(client, _combat_payload(), _EndTurn())
    assert fight.player.hp == 70

    menu = _RecordingClient()
    view = _act(menu, _card_select_payload(), _NoModelCombatAgent(), base_state=fight)
    assert menu.calls == [("choose_many", [0, 1])]
    assert view.player.hp == 70
    assert view.player.is_alive is True
    assert view.choice is not None


def test_in_combat_card_select_joins_combat_and_rewards_stay_put() -> None:
    assert _phase_for_state({"type": "card_select"}, in_combat=True) == Phase.COMBAT_PLAY
    assert _phase_for_state({"type": "card_select"}) == Phase.CARD_REWARD
    assert (
        _phase_for_state({"type": "card_select"}, in_combat=True, legacy_combat=True)
        == Phase.CARD_REWARD
    )
    for msg_type in (
        BridgeStateType.CARD_REWARD,
        BridgeStateType.CARD_BUNDLE,
        BridgeStateType.REWARD_SCREEN,
    ):
        assert _phase_for_state({"type": msg_type}, in_combat=True) == Phase.CARD_REWARD


def test_record_replay_writes_decisions_beside_the_trace(tmp_path: Path) -> None:
    replay = tmp_path / "output" / "fight.json"
    log = _DecisionLog(replay)
    assert replay.parent.is_dir()
    assert log.path == tmp_path / "output" / "fight.decisions.jsonl"

    client = _RecordingClient()
    _act(
        client,
        _combat_payload(),
        _EndTurn(),
        episode_id="bridge-ep",
        decision_index=3,
        agent_name="random",
        decision_log=log,
    )
    assert client.calls == [("end_turn",)]

    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["schema"] == "combat_decision"
    assert record["schema_version"] == 1
    assert record["episode_id"] == "bridge-ep"
    assert record["decision_index"] == 3
    assert record["chosen"]["kind"] == "end_turn"
    assert "steps" not in record
    loaded = decision_from_dict(record)
    assert loaded.chosen == EndTurn()

    per_run = tmp_path / "output" / "fight_run001.json"
    log.rotate(per_run)
    assert (tmp_path / "output" / "fight_run001.decisions.jsonl").read_text(encoding="utf-8") == (
        lines[0] + "\n"
    )
    assert log.path.read_text(encoding="utf-8") == ""


def test_keyboard_interrupt_saves_the_replay_and_returns(tmp_path: Path, monkeypatch) -> None:
    class _IdleClient:
        def __enter__(self) -> _IdleClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def receive_state(self) -> dict:
            raise KeyboardInterrupt

    monkeypatch.setattr(
        "sts2_env.bridge.agent_runner.STS2GameClient",
        lambda *args, **kwargs: _IdleClient(),
    )
    replay = tmp_path / "fight.json"

    run_agent(None, record_replay_path=str(replay))

    assert replay.is_file()
    decisions = tmp_path / "fight.decisions.jsonl"
    assert decisions.is_file()
    assert decisions.read_text(encoding="utf-8") == ""


def test_agent_runner_does_not_import_the_ppo_agent_at_module_scope() -> None:
    tree = ast.parse(Path("sts2_env/bridge/agent_runner.py").read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    banned = (
        "sb3_contrib",
        "sts2_env.agents.policies.maskable_ppo",
        "agents",
        "agents.minimum_overblock_agent",
        "agents.minimum_underblock_agent",
    )
    assert not any(module == item or module.startswith(item + ".") for module in modules for item in banned)


def test_combat_agent_choice_switches_to_the_block_heuristics() -> None:
    choice = _CombatAgentChoice(
        _NoModelCombatAgent(),
        "random",
        model_path=None,
        deterministic=True,
        legacy=False,
    )

    choice.apply("minimum_overblock")
    assert isinstance(choice.agent, MinimumOverblockAgent)
    assert choice.name == "minimum_overblock"

    choice.apply("minimum_underblock")
    assert isinstance(choice.agent, MinimumUnderblockAgent)
    assert choice.name == "minimum_underblock"

    choice.apply("default")
    assert isinstance(choice.agent, _NoModelCombatAgent)
    assert choice.name == "random"

    choice.apply("not-an-agent")
    assert isinstance(choice.agent, _NoModelCombatAgent)
    assert choice.name == "random"


def test_trained_choice_without_a_model_keeps_the_current_agent() -> None:
    choice = _CombatAgentChoice(
        _NoModelCombatAgent(),
        "random",
        model_path=None,
        deterministic=True,
        legacy=False,
    )
    current = choice.agent

    choice.apply("trained")

    assert choice.agent is current
    assert choice.name == "random"


def test_legacy_combat_ignores_the_agent_menu() -> None:
    startup = _NoModelCombatAgent()
    choice = _CombatAgentChoice(
        startup,
        "random",
        model_path=None,
        deterministic=True,
        legacy=True,
    )

    choice.apply("minimum_overblock")

    assert choice.agent is startup
    assert choice.name == "random"


def test_menu_message_switches_the_live_combat_agent(monkeypatch) -> None:
    seen: list[str] = []

    def act(self, decision) -> EndTurn:
        seen.append(type(self).__name__)
        return EndTurn()

    monkeypatch.setattr(MinimumOverblockAgent, "act", act)
    client = _ScriptedClient(
        [
            {"type": "set_combat_agent", "agent": "minimum_overblock"},
            _combat_payload(),
            {"type": "set_combat_agent", "agent": "default"},
            _combat_payload(),
        ]
    )
    monkeypatch.setattr(
        "sts2_env.bridge.agent_runner.STS2GameClient",
        lambda *args, **kwargs: client,
    )

    run_agent(None)

    assert seen == ["MinimumOverblockAgent"]
    assert client.calls[0] == "end_turn"
    assert len(client.calls) == 2


class _ScriptedClient:
    def __init__(self, messages: list[dict]) -> None:
        self._messages = list(messages)
        self.calls: list[str] = []

    def __enter__(self) -> _ScriptedClient:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def receive_state(self) -> dict:
        if self._messages:
            return self._messages.pop(0)
        raise KeyboardInterrupt

    def end_turn(self) -> None:
        self.calls.append("end_turn")

    def play_card(self, card_index: int, target_index: int = -1) -> None:
        self.calls.append("play_card")

    def use_potion(self, slot: int, target_index: int = -1) -> None:
        self.calls.append("use_potion")

    def choose(self, index: int) -> None:
        self.calls.append("choose")

    def choose_many(self, indexes: list[int]) -> None:
        self.calls.append("choose_many")

    def skip(self) -> None:
        self.calls.append("skip")
