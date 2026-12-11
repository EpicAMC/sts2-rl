"""Combat-only web UI for collecting human combat data.

The server starts straight in a fight. There is no Neow, map, shop, rest,
event, or reward screen. Each fight is a pilot setup (see
:func:`sts2_env.collection.fight.sample_pilot_setup`): a sampled encounter and
a sampled Silent deck at ascension 10, played once per draw order. When the
last draw ends, win or lose, the next sampled fight starts at once.

Logging is the :class:`RunSession` path, so rows have the same shape and go to
the same ``human.jsonl`` as the full-run UI.
"""

from __future__ import annotations

import argparse
import random
import webbrowser
from pathlib import Path
from typing import Sequence

from sts2_env.cards.factory import create_card
from sts2_env.collection.deck import ASCENSION_LEVEL, CHARACTER_ID
from sts2_env.collection.encounters import CombatEncounter, encounter_catalog
from sts2_env.collection.fight import DRAW_ORDERS_PER_FIGHT, PilotSetup, sample_pilot_setup
from sts2_env.collection.log import SOURCE_HUMAN
from sts2_env.core.enums import CardId
from sts2_env.core.rng import INT_MAX, Rng
from sts2_env.run.run_manager import RunManager
from sts2_env.web.play_run import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_RECORD_PATH,
    PlayRunHandler,
    RunSession,
    make_server,
)

COLLECTION_MODE = "collection"


class CollectionSession(RunSession):
    """A :class:`RunSession` that only ever plays freshly sampled fights."""

    def __init__(
        self,
        *,
        record_path: str | Path | None = None,
        source: str = SOURCE_HUMAN,
        seed: int | None = None,
        encounters: Sequence[CombatEncounter] | None = None,
    ) -> None:
        super().__init__(record_path=record_path, source=source)
        self.character = CHARACTER_ID
        self.ascension = ASCENSION_LEVEL
        self.sampler_seed = seed if seed is not None else random.randint(0, INT_MAX)
        self._sampler = Rng(self.sampler_seed)
        self._encounters = encounters
        self.fights_completed = 0
        self.wins = 0
        self._setup: PilotSetup | None = None

    def start(
        self,
        *,
        character: str = CHARACTER_ID,
        seed: int | None = None,
        ascension: int = ASCENSION_LEVEL,
        skip_neow: bool = True,
    ) -> dict:
        """Begin (or restart) collecting. Character and ascension are fixed."""

        with self.lock:
            if seed is not None:
                self.sampler_seed = seed
                self._sampler = Rng(seed)
            self.fights_completed = 0
            self.wins = 0
            self.last_description = ""
            self._reset_logging_state()
            self._begin_fight()
            return self.state()

    def take_action(self, action_index: int) -> dict:
        previous = self.mgr
        super().take_action(action_index)
        with self.lock:
            mgr = self.mgr
            if mgr is not None and mgr is previous and mgr.phase != RunManager.PHASE_COMBAT:
                won = mgr.phase != RunManager.PHASE_RUN_OVER
                self.fights_completed += 1
                self.wins += int(won)
                finished = self._setup.encounter.name if self._setup is not None else "fight"
                self._begin_fight()
                assert self._setup is not None
                outcome = "Victory" if won else "Defeat"
                self.last_description = (
                    f"{outcome} in {finished}. New fight: {self._setup.encounter.name}."
                )
            return self.state()

    def state(self) -> dict:
        payload = super().state()
        setup = self._setup
        payload["collection"] = {
            "mode": COLLECTION_MODE,
            "fights_completed": self.fights_completed,
            "wins": self.wins,
            "draws_per_fight": DRAW_ORDERS_PER_FIGHT,
            "encounter": setup.encounter.name if setup else "",
            "pool": setup.encounter.pool if setup else "",
            "region": setup.encounter.region if setup else "",
            "sampler_seed": self.sampler_seed,
        }
        return payload

    def _begin_fight(self) -> None:
        setup = sample_pilot_setup(self._sampler, self._encounters)
        mgr = RunManager(
            seed=setup.combat_seed,
            character_id=CHARACTER_ID,
            ascension_level=ASCENSION_LEVEL,
            start_with_neow=False,
        )
        mgr.draw_orders_per_fight = DRAW_ORDERS_PER_FIGHT
        mgr.run_state.player.deck = [
            create_card(CardId[type_id], upgraded=upgraded) for type_id, upgraded in setup.deck
        ]
        mgr.start_preset_combat(
            setup.encounter.setup,
            combat_seed=setup.combat_seed,
            encounter_seed=setup.encounter_seed,
        )
        self.mgr = mgr
        self.seed = setup.combat_seed
        self._setup = setup
        self._logged_combat_id = None


def select_encounters(
    pools: Sequence[str] | None = None,
    regions: Sequence[str] | None = None,
) -> tuple[CombatEncounter, ...] | None:
    """Filter the catalog. ``None`` for both keeps the pilot easy pools."""

    if not pools and not regions:
        return None
    chosen = tuple(
        entry
        for entry in encounter_catalog()
        if (not pools or entry.pool in pools) and (not regions or entry.region in regions)
    )
    if not chosen:
        raise ValueError(f"no encounters match pools={list(pools or [])} regions={list(regions or [])}")
    return chosen


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the STS2 combat-collection web UI.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open", action="store_true", help="Open the UI in the default browser.")
    parser.add_argument("--record-path", default=str(DEFAULT_RECORD_PATH))
    parser.add_argument("--no-record", action="store_true", help="Do not write combat records.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampler seed. Default is random so batches do not repeat setups.",
    )
    parser.add_argument(
        "--pools",
        default=None,
        help="Comma list of easy,hard,elite,boss. Default is the pilot easy pools.",
    )
    parser.add_argument(
        "--regions",
        default=None,
        help="Comma list of overgrowth,hive,glory,underdocks. Default is the pilot regions.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    record_path = None if args.no_record else args.record_path
    encounters = select_encounters(_csv(args.pools), _csv(args.regions))
    session = CollectionSession(
        record_path=record_path,
        source=SOURCE_HUMAN,
        seed=args.seed,
        encounters=encounters,
    )
    session.start()
    PlayRunHandler.session = session
    server = make_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving STS2 combat-collection web UI at {url}")
    print(f"Sampler seed {session.sampler_seed}")
    if record_path:
        print(f"Combat records append to {record_path}")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.logger.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
