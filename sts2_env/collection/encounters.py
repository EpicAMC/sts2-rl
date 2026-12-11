"""Act encounter catalogs for combat collection.

The pilot draws from the Overgrowth easy pool and the Underdocks easy pool.
Later callers can pass a wider list of :class:`CombatEncounter` values.
``encounter_pool`` stays ``easy``, ``hard``, ``elite``, or ``boss``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from sts2_env.core.rng import Rng
from sts2_env.encounters import get_act_encounter_pools

POOL_EASY = "easy"
POOL_HARD = "hard"
POOL_ELITE = "elite"
POOL_BOSS = "boss"

PILOT_REGIONS = frozenset({"overgrowth", "underdocks"})

_ACTS = (
    (0, "overgrowth"),
    (1, "hive"),
    (2, "glory"),
    (3, "underdocks"),
)
_POOL_KEYS = (
    ("weak", POOL_EASY),
    ("normal", POOL_HARD),
    ("elite", POOL_ELITE),
    ("boss", POOL_BOSS),
)

EncounterSetup = Callable[..., None]


@dataclass(frozen=True, slots=True)
class CombatEncounter:
    name: str
    region: str
    pool: str
    setup_name: str
    setup: EncounterSetup


_CATALOG: tuple[CombatEncounter, ...] | None = None
_BY_SETUP_NAME: dict[str, CombatEncounter] | None = None


def _encounter_name(setup: EncounterSetup) -> str:
    raw = getattr(setup, "__name__", "") or "unknown"
    prefix = "setup_"
    if raw.startswith(prefix):
        return raw[len(prefix):]
    return raw


def _setup_by_name() -> dict[str, CombatEncounter]:
    encounter_catalog()
    assert _BY_SETUP_NAME is not None
    return _BY_SETUP_NAME


def encounter_catalog() -> tuple[CombatEncounter, ...]:
    """Every act's easy, hard, elite, and boss setup, in pool order."""

    global _CATALOG, _BY_SETUP_NAME
    if _CATALOG is not None and _BY_SETUP_NAME is not None:
        return _CATALOG
    rows: list[CombatEncounter] = []
    by_name: dict[str, CombatEncounter] = {}
    for act_index, region in _ACTS:
        pools = get_act_encounter_pools(act_index)
        for key, pool in _POOL_KEYS:
            for setup in pools.get(key, ()):
                setup_name = getattr(setup, "__name__", "") or "unknown"
                entry = CombatEncounter(
                    name=_encounter_name(setup),
                    region=region,
                    pool=pool,
                    setup_name=setup_name,
                    setup=setup,
                )
                rows.append(entry)
                by_name[setup_name] = entry
    _CATALOG = tuple(rows)
    _BY_SETUP_NAME = by_name
    return _CATALOG


def pilot_encounters() -> tuple[CombatEncounter, ...]:
    """Overgrowth easy fights and Underdocks easy fights."""

    return tuple(
        entry
        for entry in encounter_catalog()
        if entry.pool == POOL_EASY and entry.region in PILOT_REGIONS
    )


def sample_encounter(
    rng: Rng,
    encounters: Sequence[CombatEncounter] | None = None,
) -> CombatEncounter:
    """Uniform draw. The default list is the pilot easy pools."""

    pool = list(pilot_encounters() if encounters is None else encounters)
    if not pool:
        raise ValueError("encounter pool is empty")
    return rng.choice(pool)


def describe_setup(setup_name: str) -> tuple[str, str, str]:
    """Return ``(encounter, encounter_pool, region)`` for a stored setup name.

    A name that is not a combat setup is treated as an event encounter id.
    An empty name stays unknown until the caller fills it from the fight.
    """

    if not setup_name:
        return "unknown", "unknown", ""
    entry = _setup_by_name().get(setup_name)
    if entry is not None:
        return entry.name, entry.pool, entry.region
    if setup_name.startswith("setup_"):
        return setup_name[len("setup_"):], "unknown", ""
    return setup_name, "event", ""
