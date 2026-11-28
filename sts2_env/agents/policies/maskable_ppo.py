"""MaskablePPO behind ``CombatAgent``.

This is the only policy module that imports sb3. ``from_zip`` reads the
sidecar beside the zip and selects ``legacy_bridge`` or ``combat_view_v1``.
A zip with no sidecar is ``legacy_bridge`` / ``combat_v1``. ``from_sb3``
wraps a model that is already loaded and assumes ``legacy_bridge``. Card
menus go to ``HeuristicCombatAgent`` because current checkpoints never
trained on them. The gym integer returned by ``predict`` does not leave
this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from sb3_contrib import MaskablePPO

from sts2_env.agents.actions import CombatAction
from sts2_env.agents.adapters.integer import ACTION_LAYOUT_COMBAT_V1, action_from_index, mask_from_legal
from sts2_env.agents.adapters.vector import (
    ENCODER_COMBAT_VIEW_V1,
    ENCODER_LEGACY_BRIDGE,
    encode_view,
    encode_view_legacy_bridge,
)
from sts2_env.agents.checkpoint import read_checkpoint, save_trained_zip
from sts2_env.agents.decision import CombatDecision
from sts2_env.agents.policies.heuristic import HeuristicCombatAgent

EncoderId = Literal["legacy_bridge", "combat_view_v1"]


class MaskablePPOCombatAgent:
    def __init__(
        self,
        model: Any,
        *,
        encoder: EncoderId = "legacy_bridge",
        action_layout: str = ACTION_LAYOUT_COMBAT_V1,
        deterministic: bool = True,
    ) -> None:
        if encoder not in (ENCODER_LEGACY_BRIDGE, ENCODER_COMBAT_VIEW_V1):
            raise ValueError(f"unknown encoder {encoder!r}")
        if action_layout != ACTION_LAYOUT_COMBAT_V1:
            raise ValueError(f"unknown action layout {action_layout!r}")
        self._model = model
        self.encoder = encoder
        self.action_layout = action_layout
        self._deterministic = deterministic
        self._heuristic = HeuristicCombatAgent()

    @classmethod
    def from_zip(cls, path: str, *, deterministic: bool = True) -> MaskablePPOCombatAgent:
        """Load a zip. The sidecar names the encoder. A missing sidecar is legacy."""

        spec = read_checkpoint(path)
        encoder: EncoderId = (
            ENCODER_COMBAT_VIEW_V1
            if spec.encoder == ENCODER_COMBAT_VIEW_V1
            else ENCODER_LEGACY_BRIDGE
        )
        return cls(
            MaskablePPO.load(path),
            encoder=encoder,
            action_layout=spec.action_layout,
            deterministic=deterministic,
        )

    @classmethod
    def from_sb3(
        cls,
        model: Any,
        *,
        encoder: EncoderId = "legacy_bridge",
        action_layout: str = ACTION_LAYOUT_COMBAT_V1,
        deterministic: bool = True,
    ) -> MaskablePPOCombatAgent:
        """Wrap a model that is already loaded. No sidecar is read."""

        return cls(
            model,
            encoder=encoder,
            action_layout=action_layout,
            deterministic=deterministic,
        )

    def save(self, path: str | Path) -> Path:
        """Write the zip and the sidecar that names ``encoder`` and ``action_layout``."""

        return save_trained_zip(
            self._model,
            path,
            encoder=self.encoder,
            action_layout=self.action_layout,
        )

    def act(self, decision: CombatDecision) -> CombatAction:
        if decision.state.choice is not None:
            return self._heuristic.act(decision)
        obs = (
            encode_view_legacy_bridge(decision.state)
            if self.encoder == ENCODER_LEGACY_BRIDGE
            else encode_view(decision.state)
        )
        mask = mask_from_legal(decision.legal_actions, decision.state)
        if int(mask.sum()) == 0:
            return self._heuristic.act(decision)
        predicted, _states = self._model.predict(
            obs,
            action_masks=mask,
            deterministic=self._deterministic,
        )
        index = int(np.asarray(predicted).reshape(-1)[0])
        action = action_from_index(index, decision)
        if action is None:
            raise ValueError(f"predicted gym index {index} is not a legal combat action")
        return action
