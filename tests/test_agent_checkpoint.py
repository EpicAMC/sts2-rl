"""Stage 5 checkpoint sidecar. A raw zip stays on the legacy encoder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import sts2_env.potions.all  # noqa: F401
from sts2_env.agents.actions import EndTurn
from sts2_env.agents.adapters.simulator import decision_from_combat
from sts2_env.agents.checkpoint import (
    read_checkpoint,
    sidecar_path_for,
    write_checkpoint_sidecar,
)
from sts2_env.agents.policies.maskable_ppo import MaskablePPOCombatAgent
from sts2_env.bridge.agent_runner import load_model
from sts2_env.cards.factory import create_card
from sts2_env.core.combat import CombatState
from sts2_env.core.enums import CardId


class _Save:
    def __init__(self) -> None:
        self.path: str | None = None

    def save(self, path: str) -> None:
        self.path = str(path)


class _Capture:
    def __init__(self, index: int = 0) -> None:
        self.obs = None
        self.index = index

    def predict(self, obs, action_masks, deterministic):
        self.obs = obs
        return self.index, None


def _striking() -> CombatState:
    combat = CombatState(
        player_hp=70,
        player_max_hp=70,
        deck=[],
        rng_seed=1,
        character_id="Ironclad",
    )
    combat.hand = [create_card(CardId.STRIKE_IRONCLAD)]
    combat.energy = 3
    combat.stars = 5
    return combat


def test_missing_sidecar_is_legacy_bridge(tmp_path: Path) -> None:
    spec = read_checkpoint(tmp_path / "raw_model")
    assert spec.encoder == "legacy_bridge"
    assert spec.action_layout == "combat_v1"
    assert spec.zip_path == tmp_path / "raw_model.zip"
    assert spec.sidecar is None


def test_sidecar_round_trip_names_the_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "final_model.zip"
    sidecar = write_checkpoint_sidecar(zip_path, encoder="combat_view_v1")
    assert sidecar == tmp_path / "final_model.combat.json"
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload == {
        "encoder": "combat_view_v1",
        "action_layout": "combat_v1",
        "zip": "final_model.zip",
    }
    spec = read_checkpoint(tmp_path / "final_model")
    assert spec.encoder == "combat_view_v1"
    assert spec.action_layout == "combat_v1"
    assert spec.sidecar == sidecar


def test_sidecar_rejects_a_mismatched_zip_name(tmp_path: Path) -> None:
    sidecar = sidecar_path_for(tmp_path / "final_model.zip")
    sidecar.write_text(
        json.dumps({"encoder": "legacy_bridge", "action_layout": "combat_v1", "zip": "other.zip"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="other.zip"):
        read_checkpoint(tmp_path / "final_model.zip")


def test_sidecar_rejects_an_unknown_layout(tmp_path: Path) -> None:
    sidecar = sidecar_path_for(tmp_path / "final_model.zip")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        json.dumps({"encoder": "legacy_bridge", "action_layout": "combat_v2", "zip": "final_model.zip"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="combat_v2"):
        read_checkpoint(tmp_path / "final_model.zip")


def test_save_writes_the_sidecar_from_zip_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = MaskablePPOCombatAgent(_Save(), encoder="combat_view_v1")
    zip_path = agent.save(tmp_path / "view_model")
    assert zip_path == tmp_path / "view_model.zip"
    monkeypatch.setattr(
        "sts2_env.agents.policies.maskable_ppo.MaskablePPO.load",
        lambda path: object(),
    )
    loaded = MaskablePPOCombatAgent.from_zip(str(zip_path))
    assert loaded.encoder == "combat_view_v1"
    assert loaded.action_layout == "combat_v1"


def test_from_zip_without_a_sidecar_encodes_legacy_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = tmp_path / "old.zip"
    zip_path.write_bytes(b"PK")
    monkeypatch.setattr(
        "sts2_env.agents.policies.maskable_ppo.MaskablePPO.load",
        lambda path: _Capture(),
    )
    agent = MaskablePPOCombatAgent.from_zip(str(zip_path))
    assert agent.encoder == "legacy_bridge"
    decision = decision_from_combat(_striking(), episode_id="zip-legacy")
    assert agent.act(decision) == EndTurn()
    assert agent._model.obs[4] == 0.0


def test_from_zip_sidecar_selects_the_star_channel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = tmp_path / "stars.zip"
    zip_path.write_bytes(b"PK")
    write_checkpoint_sidecar(zip_path, encoder="combat_view_v1")
    monkeypatch.setattr(
        "sts2_env.agents.policies.maskable_ppo.MaskablePPO.load",
        lambda path: _Capture(),
    )
    agent = MaskablePPOCombatAgent.from_zip(str(zip_path))
    decision = decision_from_combat(_striking(), episode_id="zip-stars")
    assert agent.act(decision) == EndTurn()
    assert agent.encoder == "combat_view_v1"
    assert agent._model.obs[4] == 1.0


def test_from_sb3_assumes_legacy_bridge() -> None:
    agent = MaskablePPOCombatAgent.from_sb3(object())
    assert agent.encoder == "legacy_bridge"
    assert agent.action_layout == "combat_v1"


def test_legacy_load_refuses_a_combat_view_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = tmp_path / "view.zip"
    zip_path.write_bytes(b"PK")
    write_checkpoint_sidecar(zip_path, encoder="combat_view_v1")
    calls: list[str] = []

    def _load(path: str):
        calls.append(path)
        return object()

    monkeypatch.setattr("sb3_contrib.MaskablePPO.load", _load)
    with pytest.raises(ValueError, match="combat_view_v1"):
        load_model(str(zip_path))
    assert calls == []


def test_legacy_load_accepts_a_raw_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = tmp_path / "old.zip"
    zip_path.write_bytes(b"PK")
    monkeypatch.setattr("sb3_contrib.MaskablePPO.load", lambda path: "loaded")
    assert load_model(str(zip_path)) == "loaded"


def test_train_combat_names_the_encoder_and_does_not_call_play_combat() -> None:
    source = Path("scripts/train_combat.py").read_text(encoding="utf-8")
    assert "save_trained_zip" in source
    assert "write_checkpoint_sidecar" in source
    assert "ENCODER_COMBAT_VIEW_V1" in source
    assert "play_combat(" not in source
