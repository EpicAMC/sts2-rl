#!/usr/bin/env python3
"""Log Silent ascension 10 easy combats from the Overgrowth and Underdocks pools.

The deck is the Silent starter plus 0-3 Silent cards. Each fight is played
once for every draw order, and each of those plays is written as schema-1
combat decisions plus one combat summary. Human fights in the web client
use the same three draw orders and the same records.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.minimum_overblock_agent import MinimumOverblockAgent
from agents.minimum_underblock_agent import MinimumUnderblockAgent
from sts2_env.collection.fight import DRAW_ORDERS_PER_FIGHT, collect_episodes
from sts2_env.collection.log import (
    SOURCE_MINIMUM_OVERBLOCK,
    SOURCE_MINIMUM_UNDERBLOCK,
    default_log_path,
)

_AGENTS = {
    SOURCE_MINIMUM_OVERBLOCK: MinimumOverblockAgent,
    SOURCE_MINIMUM_UNDERBLOCK: MinimumUnderblockAgent,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect pilot Silent ascension 10 combats.")
    parser.add_argument("--source", choices=sorted(_AGENTS), required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--randomness", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = args.output if args.output is not None else default_log_path(args.source)
    agent = _AGENTS[args.source](randomness_coefficient=args.randomness)
    summaries = collect_episodes(
        agent,
        source=args.source,
        episodes=args.episodes,
        path=path,
        seed=args.seed,
    )
    print(f"Wrote {len(summaries)} combats to {path}")
    for summary in summaries:
        print(
            f"{summary.episode_id} draw {summary.draw_index + 1}/{DRAW_ORDERS_PER_FIGHT} "
            f"{summary.region} {summary.encounter} "
            f"victory={summary.victory} hp_loss={summary.hp_loss} turns={summary.turns}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
