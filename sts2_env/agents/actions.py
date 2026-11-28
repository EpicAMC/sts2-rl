"""Semantic combat actions. Identity is ``kind`` plus refs. Indexes stay off these types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sts2_env.agents.view import EntityRef


@dataclass(frozen=True, slots=True)
class EndTurn:
    kind: Literal["end_turn"] = "end_turn"


@dataclass(frozen=True, slots=True)
class PlayCard:
    kind: Literal["play_card"] = "play_card"
    card_ref: EntityRef = ""
    target_ref: EntityRef | None = None


@dataclass(frozen=True, slots=True)
class UsePotion:
    kind: Literal["use_potion"] = "use_potion"
    potion_ref: EntityRef = ""
    target_ref: EntityRef | None = None


@dataclass(frozen=True, slots=True)
class SelectCards:
    kind: Literal["select_cards"] = "select_cards"
    card_refs: tuple[EntityRef, ...] = ()


@dataclass(frozen=True, slots=True)
class ConfirmSelection:
    kind: Literal["confirm_selection"] = "confirm_selection"


@dataclass(frozen=True, slots=True)
class SkipSelection:
    kind: Literal["skip_selection"] = "skip_selection"


CombatAction = EndTurn | PlayCard | UsePotion | SelectCards | ConfirmSelection | SkipSelection
