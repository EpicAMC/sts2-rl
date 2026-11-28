"""Sidecar that names the encoder and action layout of a PPO zip.

The file sits beside the zip and is named ``{stem}.combat.json``. A zip with
no sidecar is ``legacy_bridge`` / ``combat_v1``. The stored zip entry is the
file name, so the pair can move together.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sts2_env.agents.adapters.integer import ACTION_LAYOUT_COMBAT_V1
from sts2_env.agents.adapters.vector import ENCODER_COMBAT_VIEW_V1, ENCODER_LEGACY_BRIDGE

_ENCODERS = frozenset({ENCODER_LEGACY_BRIDGE, ENCODER_COMBAT_VIEW_V1})
_LAYOUTS = frozenset({ACTION_LAYOUT_COMBAT_V1})


@dataclass(frozen=True, slots=True)
class CheckpointSpec:
    """Encoder and action layout for one zip.

    ``sidecar`` is ``None`` when the zip has no sidecar and the defaults
    (``legacy_bridge`` / ``combat_v1``) were used.
    """

    encoder: str
    action_layout: str
    zip_path: Path
    sidecar: Path | None


def zip_path_for(path: str | Path) -> Path:
    """Path stable-baselines3 will write. An empty suffix becomes ``.zip``."""

    candidate = Path(path)
    if candidate.suffix == "":
        return candidate.with_suffix(".zip")
    return candidate


def sidecar_path_for(path: str | Path) -> Path:
    zip_path = zip_path_for(path)
    return zip_path.with_name(f"{zip_path.stem}.combat.json")


def write_checkpoint_sidecar(
    path: str | Path,
    *,
    encoder: str,
    action_layout: str = ACTION_LAYOUT_COMBAT_V1,
) -> Path:
    """Write the sidecar for ``path``. ``path`` may omit the ``.zip`` suffix."""

    _require_known(encoder, action_layout)
    zip_path = zip_path_for(path)
    sidecar = sidecar_path_for(zip_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": encoder,
        "action_layout": action_layout,
        "zip": zip_path.name,
    }
    sidecar.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return sidecar


def read_checkpoint(path: str | Path) -> CheckpointSpec:
    """Read the sidecar. A missing file is ``legacy_bridge`` / ``combat_v1``."""

    zip_path = zip_path_for(path)
    sidecar = sidecar_path_for(zip_path)
    if not sidecar.is_file():
        return CheckpointSpec(
            encoder=ENCODER_LEGACY_BRIDGE,
            action_layout=ACTION_LAYOUT_COMBAT_V1,
            zip_path=zip_path,
            sidecar=None,
        )
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"checkpoint sidecar {sidecar} is not JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint sidecar {sidecar} must be an object")
    for key in ("encoder", "action_layout", "zip"):
        if key not in payload:
            raise ValueError(f"checkpoint sidecar {sidecar} is missing {key}")
    encoder = str(payload["encoder"])
    action_layout = str(payload["action_layout"])
    _require_known(encoder, action_layout)
    named = Path(str(payload["zip"])).name
    if named != zip_path.name:
        raise ValueError(
            f"checkpoint sidecar {sidecar.name} names zip {named!r}, not {zip_path.name!r}"
        )
    return CheckpointSpec(
        encoder=encoder,
        action_layout=action_layout,
        zip_path=zip_path,
        sidecar=sidecar,
    )


def save_trained_zip(
    model: Any,
    path: str | Path,
    *,
    encoder: str,
    action_layout: str = ACTION_LAYOUT_COMBAT_V1,
) -> Path:
    """Save ``model`` the way stable-baselines3 does, then write the sidecar."""

    zip_path = zip_path_for(path)
    model.save(path)
    write_checkpoint_sidecar(zip_path, encoder=encoder, action_layout=action_layout)
    return zip_path


def _require_known(encoder: str, action_layout: str) -> None:
    if encoder not in _ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}")
    if action_layout not in _LAYOUTS:
        raise ValueError(f"unknown action layout {action_layout!r}")
