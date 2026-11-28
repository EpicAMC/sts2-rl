"""Agent-facing combat API.

Hosts import ``sts2_env.agents.adapters``. Policies import this package.
Neither surface exports execution commands.
"""

from sts2_env.agents.actions import (
    CombatAction,
    ConfirmSelection,
    EndTurn,
    PlayCard,
    SelectCards,
    SkipSelection,
    UsePotion,
)
from sts2_env.agents.decision import CombatDecision, LegalAction
from sts2_env.agents.protocol import CombatAgent
from sts2_env.agents.record import (
    SCHEMA,
    SCHEMA_VERSION,
    SIMULATOR_CONTENT_REVISION,
    DecisionRecord,
    decision_from_dict,
    decision_to_dict,
)
from sts2_env.agents.view import (
    CardView,
    ChoiceView,
    CombatView,
    CreatureView,
    EntityRef,
    IntentView,
    PotionView,
)

__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "SIMULATOR_CONTENT_REVISION",
    "CardView",
    "ChoiceView",
    "CombatAction",
    "CombatAgent",
    "CombatDecision",
    "CombatView",
    "ConfirmSelection",
    "CreatureView",
    "DecisionRecord",
    "EndTurn",
    "EntityRef",
    "IntentView",
    "LegalAction",
    "PlayCard",
    "PotionView",
    "SelectCards",
    "SkipSelection",
    "UsePotion",
    "decision_from_dict",
    "decision_to_dict",
]
