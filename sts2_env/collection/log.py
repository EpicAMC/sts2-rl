"""Shared combat-decision log for human play and heuristic play.

Both callers write schema-1 ``combat_decision`` rows through
``decision_to_dict`` and ``combat_summary`` rows through
``record_combat_summary``. A file from one source can be concatenated with a
file from another source. ``source`` on every row is who acted
(``human``, ``minimum_overblock``, ``minimum_underblock``). The nested
combat view keeps its host source (``simulator`` or ``bridge``).

Each decision row also carries ``terminal_hp_loss``, the ``hp_loss`` of the
summary that closes its episode. Decision rows are held until that summary
arrives, then written ahead of it. Rows of an episode that ends without a
summary are written with ``terminal_hp_loss`` null.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sts2_env.agents.actions import CombatAction
from sts2_env.agents.decision import CombatDecision
from sts2_env.agents.record import SIMULATOR_CONTENT_REVISION, decision_to_dict

SOURCE_HUMAN = "human"
SOURCE_MINIMUM_OVERBLOCK = "minimum_overblock"
SOURCE_MINIMUM_UNDERBLOCK = "minimum_underblock"

SUMMARY_SCHEMA = "combat_summary"
SUMMARY_SCHEMA_VERSION = 1

DEFAULT_COLLECTION_DIR = Path("output/combat_collection")


def new_episode_id() -> str:
    """One id for every record that belongs to a single combat."""

    return str(uuid.uuid4())


def default_log_path(source: str) -> Path:
    return DEFAULT_COLLECTION_DIR / f"{source}.jsonl"


@dataclass(frozen=True, slots=True)
class CombatSummary:
    """HP result of one combat. ``deck`` is ``(type_id, upgraded)`` in deck order."""

    episode_id: str
    source: str
    encounter: str
    encounter_pool: str
    victory: bool
    starting_hp: int
    ending_hp: int
    hp_loss: int
    turns: int
    region: str = ""
    deck: tuple[tuple[str, bool], ...] = ()
    fight_id: str = ""
    draw_index: int = 0


def summary_to_dict(summary: CombatSummary) -> dict[str, Any]:
    return {
        "schema": SUMMARY_SCHEMA,
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "content_revision": SIMULATOR_CONTENT_REVISION,
        "episode_id": summary.episode_id,
        "source": summary.source,
        "encounter": summary.encounter,
        "encounter_pool": summary.encounter_pool,
        "region": summary.region,
        "victory": summary.victory,
        "starting_hp": summary.starting_hp,
        "ending_hp": summary.ending_hp,
        "hp_loss": summary.hp_loss,
        "turns": summary.turns,
        "fight_id": summary.fight_id,
        "draw_index": summary.draw_index,
        "deck": [
            {"type_id": type_id, "upgraded": upgraded}
            for type_id, upgraded in summary.deck
        ],
    }


class CombatLogger:
    """Append decisions and combat summaries for one demonstrator.

    ``path`` may be omitted. Rows are kept on ``records`` either way. A
    decision row is on ``records`` at once and reaches the file when its
    episode's summary is recorded, another episode begins, or the logger
    closes.
    """

    def __init__(self, path: str | Path | None, *, source: str) -> None:
        if not source:
            raise ValueError("source is required")
        self.source = source
        self.path = None if path is None else Path(path)
        self.records: list[dict[str, Any]] = []
        self._episode_id: str | None = None
        self._decision_index = 0
        self._pending: list[dict[str, Any]] = []
        self._handle = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8")

    def close(self) -> None:
        self._flush_pending(None)
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def begin_episode(self, episode_id: str) -> str:
        if not episode_id:
            raise ValueError("episode_id is required")
        if episode_id != self._episode_id:
            self._flush_pending(None)
        self._episode_id = episode_id
        self._decision_index = 0
        return episode_id

    def record_decision(
        self,
        decision: CombatDecision,
        chosen: CombatAction,
    ) -> dict[str, Any]:
        """Serialize one applied combat action and append it.

        The row is schema-1. ``source`` and ``agent`` are this logger's
        demonstrator. ``state.source`` stays the host that built the view.
        """

        episode_id = decision.state.episode_id
        if not episode_id:
            raise ValueError("episode_id is required on a decision record")
        if episode_id != self._episode_id:
            self.begin_episode(episode_id)
        index = self._decision_index
        self._decision_index += 1
        payload = decision_to_dict(
            decision,
            chosen=chosen,
            decision_index=index,
            agent=self.source,
        )
        payload["source"] = self.source
        payload["terminal_hp_loss"] = None
        self.records.append(payload)
        self._pending.append(payload)
        return payload

    def record_combat_summary(self, summary: CombatSummary) -> dict[str, Any]:
        if not summary.episode_id:
            raise ValueError("episode_id is required on a combat summary")
        if summary.source != self.source:
            raise ValueError(
                f"summary source {summary.source!r} does not match logger source {self.source!r}"
            )
        if summary.episode_id == self._episode_id:
            self._flush_pending(summary.hp_loss)
        else:
            self._flush_pending(None)
        payload = summary_to_dict(summary)
        self.records.append(payload)
        self._write(payload)
        return payload

    def _flush_pending(self, hp_loss: int | None) -> None:
        for payload in self._pending:
            payload["terminal_hp_loss"] = hp_loss
            self._write(payload)
        self._pending = []

    def _write(self, payload: dict[str, Any]) -> None:
        if self._handle is None:
            return
        self._handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._handle.flush()
