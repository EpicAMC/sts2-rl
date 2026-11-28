"""Host entry points. Execution commands stay in ``_commands`` and are not exported."""

from sts2_env.agents.adapters.bridge import decision_from_bridge
from sts2_env.agents.adapters.simulator import apply, decision_from_combat

__all__ = ["apply", "decision_from_bridge", "decision_from_combat"]
