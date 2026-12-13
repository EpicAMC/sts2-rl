"""Build a tabular (state, action) -> terminal_hp_loss dataset for tree models.

Reads the ``combat_decision`` / ``combat_summary`` JSONL files written by
``sts2_env.collection`` (default: ``output/combat_collection/*.jsonl``) and
writes

* ``state_action_features.parquet`` (or ``.csv`` when pyarrow is missing):
  one row per logged decision, all feature columns in manifest order, then the
  target ``terminal_hp_loss``, then ``meta_*`` grouping columns that are NOT
  features (``meta_episode_id``, ``meta_fight_id``, ``meta_source``).
* ``feature_manifest.csv``: every feature column, in order.

This script only builds features. It has no training or evaluation code.

Scope: Silent, ascension 10, Act 1 easy-pool combats, no relic / potion /
enchantment features. Every row is the action the demonstrator actually
chose (``chosen``), because ``terminal_hp_loss`` is only known for that path.

Row filter (counts are printed at the end):

* the decision's episode must have a ``combat_summary`` whose
  ``encounter_pool`` is ``easy`` and whose region is Act 1 (overgrowth /
  underdocks);
* the chosen action must be ``play_card``, ``end_turn``, or a card-menu action
  (``select_cards``, ``confirm_selection``, ``skip_selection``). Menu actions
  are only kept on a row whose state has an open card menu, and ``play_card`` /
  ``end_turn`` only on a row without one;
* at most 3 enemy slots, and ``terminal_hp_loss`` must be present.

Card-menu rows (e.g. Survivor's "Choose a hand card to discard"):

* ``action_select_cards`` / ``action_confirm_selection`` /
  ``action_skip_selection`` are the action type flags. A ``select_cards``
  action sets ``action_card_<ID>`` for each chosen card (a count, so two picks
  of the same card give 2). A multi-select menu is logged one toggle at a time,
  then a ``confirm_selection`` row with no card.
* ``action_cost``, ``action_star_cost``, ``action_base_damage`` and
  ``action_base_block`` describe the chosen card(s), summed. Nothing is paid
  for a menu pick, so this is the card's printed cost (negative curse costs
  clamp to 0), not an energy spend.
* ``menu_*`` columns describe the open menu: ``menu_is_open``,
  ``menu_min_select``, ``menu_max_select``, ``menu_num_selected``,
  ``menu_num_options``, ``menu_can_confirm``, plus one-hot
  ``menu_source_pile_<pile>`` and ``menu_prompt_<prompt>`` (discovered from the
  data). They are 0 on non-menu rows.
* The card that opened the menu is in no pile at that moment (it sits in the
  play pile). It is taken from the episode's preceding ``play_card`` decision
  and removed from the inferred exhaust pile.
* Nothing in hand is playable while a menu is open (the log reports
  ``playable`` false), so ``playable_*`` and the ``available_*_in_hand``
  features are 0 on menu rows. ``target_*`` features are 0 as well.

Notes on fields the log does not record exactly:

* ``draw_ids`` / ``discard_ids`` carry card ids only, with no upgrade flag, and
  there is no exhaust id list (only ``exhaust_count``). Upgrade status of pile
  cards is inferred from the fight's starting deck (``combat_summary.deck``)
  minus the hand. The exhaust pile is the deck cards that are in no other pile,
  with POWER cards dropped first if that leaves more cards than
  ``exhaust_count`` (a played Power is in no pile). Generated cards that were
  exhausted (e.g. Shivs) cannot be recovered. In the current data no deck holds
  an upgraded card, so the inference is exact there.
* Enemy slot ``i`` is the enemy's position in the state's enemy list. A dead
  enemy keeps its slot but every feature of that slot is 0 (``exists`` = 0).
* An enemy may show several intents. ``intent_hits`` is the sum of hits of its
  attacking intents, ``intent_damage`` is the per-hit damage averaged over
  those hits (so ``intent_damage * intent_hits`` is the enemy's total damage),
  and each intent type flag is on if any intent maps to it. ``DEBUFF_STRONG``
  maps to debuff; ``STATUS_CARD``, ``STUN`` and anything else map to unknown.
* ``base_damage`` / ``base_block`` ignore Strength, Weak, Vulnerable, Dexterity
  and so on; ``target_*`` features use them as the spec says.

Run from the repo root::

    .venv\\Scripts\\python.exe ML\\build_state_action_features.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_INPUT_DIR = REPO_ROOT / "output" / "combat_collection"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "ML" / "features"
DATASET_STEM = "state_action_features"
TARGET = "terminal_hp_loss"

MAX_ENEMY_SLOTS = 3
ACT1_REGIONS = {"overgrowth", "underdocks"}
PLAY_KINDS = {"play_card", "end_turn"}
MENU_KINDS = {"select_cards", "confirm_selection", "skip_selection"}
ACTION_KINDS = PLAY_KINDS | MENU_KINDS
MENU_NUMERIC_FEATURES = [
    "menu_is_open",
    "menu_min_select",
    "menu_max_select",
    "menu_num_selected",
    "menu_num_options",
    "menu_can_confirm",
]

GLOBAL_FEATURES = [
    "round_number",
    "player_hp",
    "player_max_hp",
    "player_block",
    "energy",
    "max_energy",
    "draw_count",
    "discard_count",
    "exhaust_count",
    "num_enemies_alive",
]
INTENT_FLAGS = ["attack", "multi_attack", "debuff", "buff", "defend", "unknown"]
INTENT_NAME_TO_FLAG = {
    "ATTACK": "attack",
    "MULTI_ATTACK": "multi_attack",
    "DEBUFF": "debuff",
    "DEBUFF_STRONG": "debuff",
    "BUFF": "buff",
    "DEFEND": "defend",
}
ATTACK_INTENTS = {"ATTACK", "MULTI_ATTACK"}
PILES = ("hand", "draw", "discard", "exhaust")
ENGINEERED_FEATURES = [
    "incoming_damage",
    "incoming_hits",
    "total_enemy_hp_alive",
    "min_enemy_hp_alive",
    "max_enemy_hp_alive",
    "total_enemy_block_alive",
    "available_attack_damage_in_hand",
    "available_block_in_hand",
    "cards_in_hand",
    "playable_cards",
    "playable_attacks",
    "playable_skills",
]
TARGET_FEATURES = [
    "target_current_hp",
    "target_current_block",
    "target_effective_hp",
    "target_intent_damage",
    "target_intent_hits",
    "target_is_attacking",
    "target_is_debuffing",
    "target_is_buffing",
    "target_remaining_hp_after_action",
    "target_would_die_from_action",
]
ACTION_META_FEATURES = [
    "action_cost",
    "action_star_cost",
    "action_base_damage",
    "action_base_block",
]


# --------------------------------------------------------------------------
# Naming helpers
# --------------------------------------------------------------------------


def _slug(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def card_suffix(type_id: str, upgraded: bool) -> str:
    return f"{type_id}_PLUS" if upgraded else type_id


def silent_card_pool() -> list[str]:
    """Silent class cards (single-player), as the type ids the log uses."""
    from sts2_env.cards.factory import matches_player_count
    from sts2_env.characters.all import get_character

    return sorted(
        card_id.name
        for card_id in get_character("Silent").card_pool
        if matches_player_count(card_id, is_multiplayer=False)
    )


def _is_power_card(type_id: str) -> bool:
    try:
        from sts2_env.cards.factory import card_metadata
        from sts2_env.core.enums import CardId, CardType

        return card_metadata(CardId[type_id]).card_type is CardType.POWER
    except Exception:  # unknown / generated card
        return False


# --------------------------------------------------------------------------
# Per-row feature construction
# --------------------------------------------------------------------------


def _intent_summary(enemy: dict) -> dict:
    """Collapse an enemy's intent list into the slot's intent features."""
    flags: set[str] = set()
    total_damage = 0.0
    hits = 0
    intents = enemy.get("intents") or []
    for intent in intents:
        name = str(intent.get("intent", "")).upper()
        flags.add(INTENT_NAME_TO_FLAG.get(name, "unknown"))
        if name in ATTACK_INTENTS:
            n = int(intent.get("hits") or 0)
            hits += n
            total_damage += float(intent.get("damage") or 0) * n
    if not intents:
        flags.add("unknown")
    per_hit = total_damage / hits if hits else 0.0
    return {"flags": flags, "damage": per_hit, "hits": hits, "total": total_damage}


def _deck_variants(deck: list[dict]) -> dict[str, list[int]]:
    """type_id -> [base_count, upgraded_count] for the starting deck."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for card in deck:
        out[card["type_id"]][1 if card.get("upgraded") else 0] += 1
    return out


def _pile_columns(
    state: dict,
    deck: list[dict],
    stats: Counter,
    in_play: tuple[str, bool] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """hand / draw / discard / exhaust counts keyed by (type_id + _PLUS?).

    ``in_play`` is the (type_id, upgraded) of a card that is mid-resolution
    (the card that opened an open menu): it is in no pile.
    """
    hand: Counter = Counter()
    for card in state["hand"]:
        hand[card_suffix(card["type_id"], bool(card.get("upgraded")))] += 1

    avail = {t: list(v) for t, v in _deck_variants(deck).items()}  # [base, upg]
    removed = [(c["type_id"], bool(c.get("upgraded"))) for c in state["hand"]]
    if in_play is not None:
        removed.append(in_play)
    for type_id, upgraded in removed:
        slot = avail.get(type_id)
        if slot is not None:
            i = 1 if upgraded else 0
            slot[i] = max(0, slot[i] - 1)

    def assign(ids: list[str]) -> Counter:
        counts = Counter(ids)
        cols: Counter = Counter()
        for type_id, n in counts.items():
            slot = avail.get(type_id)
            if slot is None:  # generated card, never in the starting deck
                cols[type_id] += n
                continue
            base_left, upg_left = slot
            take_upg = 0
            if upg_left and base_left:
                stats["ambiguous_upgrade_split"] += 1
                take_upg = min(upg_left, int(round(n * upg_left / (base_left + upg_left))))
            elif upg_left:
                take_upg = min(upg_left, n)
            take_base = min(base_left, n - take_upg)
            slot[0] -= take_base
            slot[1] -= take_upg
            rest = n - take_upg - take_base  # more copies than the deck holds
            if take_upg:
                cols[card_suffix(type_id, True)] += take_upg
            if take_base + rest:
                cols[type_id] += take_base + rest
        return cols

    draw = assign(list(state["draw_ids"]))
    discard = assign(list(state["discard_ids"]))

    # Whatever deck copies are in no other pile are exhausted (or in play).
    leftover: list[tuple[str, bool]] = []
    for type_id, (base_left, upg_left) in avail.items():
        leftover += [(type_id, False)] * base_left + [(type_id, True)] * upg_left
    excess = len(leftover) - int(state["exhaust_count"])
    if excess > 0:
        kept = []
        for type_id, upgraded in leftover:
            if excess > 0 and _is_power_card(type_id):
                excess -= 1
                continue
            kept.append((type_id, upgraded))
        leftover = kept
    exhaust: Counter = Counter(card_suffix(t, u) for t, u in leftover)
    return hand, draw, discard, exhaust


def featurize(
    row: dict, summary: dict, stats: Counter, seen_cards: set[tuple[str, bool]]
) -> dict[str, float] | None:
    """Return {feature_name: value} (zeros omitted) or None if row is skipped."""
    state = row["state"]
    chosen = row["chosen"]
    enemies = state["enemies"]
    if len(enemies) > MAX_ENEMY_SLOTS:
        stats["skip_too_many_enemies"] += 1
        return None

    f: dict[str, float] = {}

    def put(name: str, value: float) -> None:
        if value:
            f[name] = float(value)

    # 1. Global ---------------------------------------------------------
    player = state["player"]
    alive = [e for e in enemies if e.get("is_alive")]
    put("round_number", state["round_number"])
    put("player_hp", player["hp"])
    put("player_max_hp", player["max_hp"])
    put("player_block", player["block"])
    put("energy", state["energy"])
    put("max_energy", state["max_energy"])
    put("draw_count", state["draw_count"])
    put("discard_count", state["discard_count"])
    put("exhaust_count", state["exhaust_count"])
    put("num_enemies_alive", len(alive))

    # 2. Player powers --------------------------------------------------
    for name, amount in player["powers"]:
        col = f"player_power_{_slug(name)}"
        f[col] = f.get(col, 0.0) + float(amount)

    # 3. Enemy slots ----------------------------------------------------
    slot_info: dict[int, dict] = {}
    for i, enemy in enumerate(enemies):
        if not enemy.get("is_alive"):
            continue
        p = f"enemy_{i}_"
        info = _intent_summary(enemy)
        slot_info[i] = {"enemy": enemy, "intent": info}
        f[p + "exists"] = 1.0
        put(p + "hp", enemy["hp"])
        put(p + "max_hp", enemy["max_hp"])
        put(p + "block", enemy["block"])
        put(p + "intent_damage", info["damage"])
        put(p + "intent_hits", info["hits"])
        for flag in info["flags"]:
            f[f"{p}intent_{flag}"] = 1.0
        for name, amount in enemy["powers"]:
            col = f"{p}power_{_slug(name)}"
            f[col] = f.get(col, 0.0) + float(amount)
        f[f"{p}type_{enemy['type_id']}"] = 1.0

    # 4-7. Piles --------------------------------------------------------
    hand, draw, discard, exhaust = _pile_columns(
        state, summary["deck"], stats, row.get("_in_play")
    )
    for prefix, counts in zip(PILES, (hand, draw, discard, exhaust)):
        for suffix, n in counts.items():
            f[f"{prefix}_{suffix}"] = float(n)
            base = suffix[:-5] if suffix.endswith("_PLUS") else suffix
            seen_cards.add((base, suffix.endswith("_PLUS")))

    # 8. Action ---------------------------------------------------------
    kind = chosen["kind"]
    action_card = None
    target_slot = None
    choice = state.get("choice")
    if kind == "end_turn":
        f["action_end_turn"] = 1.0
    elif kind in MENU_KINDS:
        if choice is None:
            stats["skip_menu_action_without_menu"] += 1
            return None
        f[f"action_{kind}"] = 1.0
        cards = {c["ref"]: c for c in choice["cards"]}
        cost = star_cost = damage = block = 0
        for ref in chosen.get("card_refs") or []:
            card = cards.get(ref)
            if card is None:
                stats["skip_menu_card_not_offered"] += 1
                return None
            upgraded = bool(card.get("upgraded"))
            col = f"action_card_{card_suffix(card['type_id'], upgraded)}"
            f[col] = f.get(col, 0.0) + 1.0
            seen_cards.add((card["type_id"], upgraded))
            cost += max(0, card.get("cost") or 0)
            star_cost += max(0, card.get("star_cost") or 0)
            damage += card.get("base_damage") or 0
            block += card.get("base_block") or 0
        put("action_cost", cost)
        put("action_star_cost", star_cost)
        put("action_base_damage", damage)
        put("action_base_block", block)
    else:
        f["action_play_card"] = 1.0
        action_card = next((c for c in state["hand"] if c["ref"] == chosen["card_ref"]), None)
        if action_card is None:
            stats["skip_action_card_not_in_hand"] += 1
            return None
        upgraded = bool(action_card.get("upgraded"))
        f[f"action_card_{card_suffix(action_card['type_id'], upgraded)}"] = 1.0
        seen_cards.add((action_card["type_id"], upgraded))
        target_ref = chosen.get("target_ref")
        if target_ref is not None:
            for i, enemy in enumerate(enemies):
                if enemy["ref"] == target_ref:
                    target_slot = i
                    break
            if target_slot is None:
                stats["targeted_non_enemy"] += 1  # e.g. ally target: no flag
            else:
                f[f"action_target_enemy_{target_slot}"] = 1.0

        # Prefer the legal-action row's cost (it reflects cost modifiers).
        cost = action_card.get("cost")
        star_cost = action_card.get("star_cost")
        for legal in row.get("legal_actions", []):
            act = legal["action"]
            if (
                act.get("kind") == "play_card"
                and act.get("card_ref") == chosen["card_ref"]
                and act.get("target_ref") == target_ref
            ):
                if legal.get("energy_cost") is not None:
                    cost = legal["energy_cost"]
                if legal.get("star_cost") is not None:
                    star_cost = legal["star_cost"]
                break
        put("action_cost", cost or 0)
        put("action_star_cost", star_cost or 0)
        put("action_base_damage", action_card.get("base_damage") or 0)
        put("action_base_block", action_card.get("base_block") or 0)

    # 8b. Card-menu context (0 when no menu is open) --------------------
    if choice is not None:
        f["menu_is_open"] = 1.0
        put("menu_min_select", choice.get("min_select") or 0)
        put("menu_max_select", choice.get("max_select") or 0)
        put("menu_num_selected", len(choice.get("selected") or []))
        put("menu_num_options", len(choice.get("cards") or []))
        put("menu_can_confirm", 1.0 if choice.get("can_confirm") else 0.0)
        f[f"menu_source_pile_{_slug(choice.get('source_pile') or 'unknown')}"] = 1.0
        f[f"menu_prompt_{_slug(choice.get('prompt') or 'unknown')}"] = 1.0

    # 9. Engineered -----------------------------------------------------
    hits_alive = sum(slot_info[i]["intent"]["hits"] for i in slot_info)
    incoming = sum(slot_info[i]["intent"]["total"] for i in slot_info)
    hp_alive = [e["hp"] for e in alive]
    put("incoming_damage", incoming)
    put("incoming_hits", hits_alive)
    put("total_enemy_hp_alive", sum(hp_alive))
    put("min_enemy_hp_alive", min(hp_alive) if hp_alive else 0)
    put("max_enemy_hp_alive", max(hp_alive) if hp_alive else 0)
    put("total_enemy_block_alive", sum(e["block"] for e in alive))
    playable = [c for c in state["hand"] if c.get("playable")]
    put(
        "available_attack_damage_in_hand",
        sum(c.get("base_damage") or 0 for c in playable if c["card_type"] == "ATTACK"),
    )
    put("available_block_in_hand", sum(c.get("base_block") or 0 for c in playable))
    put("cards_in_hand", len(state["hand"]))
    put("playable_cards", len(playable))
    put("playable_attacks", sum(1 for c in playable if c["card_type"] == "ATTACK"))
    put("playable_skills", sum(1 for c in playable if c["card_type"] == "SKILL"))

    # 10. Target-specific -----------------------------------------------
    if target_slot is not None and target_slot in slot_info:
        enemy = slot_info[target_slot]["enemy"]
        info = slot_info[target_slot]["intent"]
        damage = float(action_card.get("base_damage") or 0)
        effective = enemy["hp"] + enemy["block"]
        put("target_current_hp", enemy["hp"])
        put("target_current_block", enemy["block"])
        put("target_effective_hp", effective)
        put("target_intent_damage", info["damage"])
        put("target_intent_hits", info["hits"])
        f["target_is_attacking"] = 1.0 if info["flags"] & {"attack", "multi_attack"} else 0.0
        f["target_is_debuffing"] = 1.0 if "debuff" in info["flags"] else 0.0
        f["target_is_buffing"] = 1.0 if "buff" in info["flags"] else 0.0
        put("target_remaining_hp_after_action", max(0.0, effective - damage))
        f["target_would_die_from_action"] = 1.0 if damage > 0 and damage >= effective else 0.0

    return f


# --------------------------------------------------------------------------
# Reading the JSONL logs
# --------------------------------------------------------------------------


def iter_labeled_rows(paths: list[Path], stats: Counter):
    """Yield (row, summary) for every decision whose episode has a summary.

    Decisions are written just before their episode's summary, so rows are
    buffered per episode until the summary arrives.
    """
    for path in paths:
        pending: dict[str, list[dict]] = defaultdict(list)
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                schema = rec.get("schema")
                if schema == "combat_decision":
                    pending[rec["episode_id"]].append(rec)
                elif schema == "combat_summary":
                    rows = pending.pop(rec["episode_id"], [])
                    if rec.get("encounter_pool") != "easy" or rec.get("region") not in ACT1_REGIONS:
                        stats["skip_not_act1_easy"] += len(rows)
                        continue
                    rows.sort(key=lambda r: r.get("decision_index", 0))
                    in_play = None  # (type_id, upgraded) of the card being resolved
                    for row in rows:
                        row["_in_play"] = in_play if row["state"].get("choice") else None
                        chosen = row["chosen"]
                        if chosen["kind"] == "play_card":
                            card = next(
                                (c for c in row["state"]["hand"] if c["ref"] == chosen["card_ref"]),
                                None,
                            )
                            in_play = (card["type_id"], bool(card.get("upgraded"))) if card else None
                        elif chosen["kind"] == "end_turn":
                            in_play = None
                        yield row, rec
        stats["skip_no_summary"] += sum(len(v) for v in pending.values())


def build(paths: list[Path]):
    stats: Counter = Counter()
    seen_cards: set[tuple[str, bool]] = set()
    names: dict[str, int] = {}
    rows_idx = array("i")
    cols_idx = array("i")
    vals = array("f")
    targets = array("f")
    meta: list[tuple[str, str, str]] = []

    n = 0
    for row, summary in iter_labeled_rows(paths, stats):
        stats["rows_seen"] += 1
        kind = row["chosen"]["kind"]
        menu_open = row["state"].get("choice") is not None
        if kind not in ACTION_KINDS:
            stats["skip_unsupported_action_kind"] += 1
            continue
        if menu_open != (kind in MENU_KINDS):
            stats["skip_action_menu_mismatch"] += 1
            continue
        y = row.get("terminal_hp_loss")
        if y is None:
            y = summary.get("hp_loss")
        if y is None:
            stats["skip_no_target"] += 1
            continue
        feats = featurize(row, summary, stats, seen_cards)
        if feats is None:
            continue
        for name, value in feats.items():
            j = names.setdefault(name, len(names))
            rows_idx.append(n)
            cols_idx.append(j)
            vals.append(value)
        targets.append(float(y))
        meta.append((row["episode_id"], summary.get("fight_id") or "", row.get("source", "")))
        n += 1
    stats["rows_kept"] = n
    return stats, seen_cards, names, rows_idx, cols_idx, vals, targets, meta


# --------------------------------------------------------------------------
# Column ordering
# --------------------------------------------------------------------------


def ordered_columns(names: dict[str, int], seen_cards: set[tuple[str, bool]]):
    """Return [(column, group)] in spec order, with dynamic columns discovered."""
    pool = silent_card_pool()
    extras = sorted({t for t, _ in seen_cards} - set(pool))
    upgraded_extras = {t for t, u in seen_cards if u}

    card_suffixes: list[str] = []
    for t in pool:
        card_suffixes += [t, f"{t}_PLUS"]
    for t in extras:
        card_suffixes.append(t)
        if t in upgraded_extras:
            card_suffixes.append(f"{t}_PLUS")

    def discovered(prefix: str) -> list[str]:
        return sorted(n[len(prefix):] for n in names if n.startswith(prefix))

    player_powers = discovered("player_power_")
    enemy_powers = sorted({n.split("_power_", 1)[1] for n in names if re.match(r"enemy_\d+_power_", n)})
    enemy_types = sorted({n.split("_type_", 1)[1] for n in names if re.match(r"enemy_\d+_type_", n)})

    cols: list[tuple[str, str]] = []
    cols += [(c, "global") for c in GLOBAL_FEATURES]
    cols += [(f"player_power_{p}", "player_power") for p in player_powers]
    for i in range(MAX_ENEMY_SLOTS):
        p = f"enemy_{i}_"
        g = f"enemy_{i}"
        cols += [(p + s, g) for s in ("exists", "hp", "max_hp", "block", "intent_damage", "intent_hits")]
        cols += [(f"{p}intent_{flag}", g) for flag in INTENT_FLAGS]
        cols += [(f"{p}power_{pw}", g) for pw in enemy_powers]
        cols += [(f"{p}type_{t}", g) for t in enemy_types]
    for prefix in PILES:
        cols += [(f"{prefix}_{s}", f"{prefix}_pile" if prefix != "hand" else "hand") for s in card_suffixes]
    cols += [("action_play_card", "action"), ("action_end_turn", "action")]
    cols += [
        (f"action_{k}", "action")
        for k in sorted(MENU_KINDS)
        if k != "skip_selection" or "action_skip_selection" in names
    ]
    cols += [(f"action_card_{s}", "action") for s in card_suffixes]
    cols += [(f"action_target_enemy_{i}", "action") for i in range(MAX_ENEMY_SLOTS)]
    cols += [(c, "action") for c in ACTION_META_FEATURES]
    cols += [(c, "card_menu") for c in MENU_NUMERIC_FEATURES]
    cols += [(f"menu_source_pile_{s}", "card_menu") for s in discovered("menu_source_pile_")]
    cols += [(f"menu_prompt_{s}", "card_menu") for s in discovered("menu_prompt_")]
    cols += [(c, "engineered") for c in ENGINEERED_FEATURES]
    cols += [(c, "target") for c in TARGET_FEATURES]

    unknown = set(names) - {c for c, _ in cols}
    if unknown:
        raise RuntimeError(f"features without a column slot: {sorted(unknown)[:10]}")
    return cols


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def write_dataset(out_dir: Path, columns: list[str], X: np.ndarray, y: np.ndarray, meta, fmt: str):
    meta_cols = {
        "meta_episode_id": [m[0] for m in meta],
        "meta_fight_id": [m[1] for m in meta],
        "meta_source": [m[2] for m in meta],
    }
    if fmt == "parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            print("pyarrow is not installed; falling back to CSV.")
            fmt = "csv"
    if fmt == "parquet":
        arrays = {c: pa.array(X[:, j]) for j, c in enumerate(columns)}
        arrays[TARGET] = pa.array(y)
        for k, v in meta_cols.items():
            arrays[k] = pa.array(v)
        path = out_dir / f"{DATASET_STEM}.parquet"
        pq.write_table(pa.table(arrays), path, compression="zstd")
        return path
    path = out_dir / f"{DATASET_STEM}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns + [TARGET] + list(meta_cols))
        for r in range(X.shape[0]):
            writer.writerow(
                [f"{v:g}" for v in X[r]] + [f"{y[r]:g}"] + [meta_cols[k][r] for k in meta_cols]
            )
    return path


def write_manifest(out_dir: Path, cols: list[tuple[str, str]]) -> Path:
    path = out_dir / "feature_manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "feature", "group"])
        for i, (name, group) in enumerate(cols):
            writer.writerow([i, name, group])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="JSONL file stems to read (default: every *.jsonl in the input dir)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--format", choices=("parquet", "csv"), default="parquet")
    args = parser.parse_args()

    if args.sources:
        paths = [args.input_dir / f"{s}.jsonl" for s in args.sources]
    else:
        paths = sorted(args.input_dir.glob("*.jsonl"))
    missing = [p for p in paths if not p.exists()]
    if missing or not paths:
        raise SystemExit(f"input not found: {missing or args.input_dir}")

    print("reading:", ", ".join(p.name for p in paths))
    stats, seen_cards, names, rows_idx, cols_idx, vals, targets, meta = build(paths)
    n = stats["rows_kept"]
    if n == 0:
        raise SystemExit("no rows survived the filters")

    col_info = ordered_columns(names, seen_cards)
    columns = [c for c, _ in col_info]
    position = {c: j for j, c in enumerate(columns)}
    remap = np.empty(len(names), dtype=np.int64)
    for name, j in names.items():
        remap[j] = position[name]

    X = np.zeros((n, len(columns)), dtype=np.float32, order="F")
    X[np.frombuffer(rows_idx, dtype=np.int32), remap[np.frombuffer(cols_idx, dtype=np.int32)]] = (
        np.frombuffer(vals, dtype=np.float32)
    )
    y = np.frombuffer(targets, dtype=np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = write_dataset(args.output_dir, columns, X, y, meta, args.format)
    manifest_path = write_manifest(args.output_dir, col_info)

    print()
    for key in sorted(k for k in stats if k != "rows_kept"):
        print(f"  {key}: {stats[key]}")
    print()
    print(f"number_of_rows:     {n}")
    print(f"number_of_features: {len(columns)}")
    print(f"target_mean:        {float(y.mean()):.6f}")
    print(f"target_std:         {float(y.std()):.6f}")
    print(f"dataset:  {dataset_path}")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
