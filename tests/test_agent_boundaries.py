"""Import boundary for the combat agent package. See architecture invariant I9 and I11."""

from __future__ import annotations

import ast
from pathlib import Path

import sts2_env.agents as agents
import sts2_env.agents.adapters as adapters

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "sts2_env" / "agents"

_HOST_BANNED = (
    "sts2_env.run",
    "sts2_env.bridge",
    "sts2_env.core.combat",
    "sts2_env.agents.adapters._commands",
    "gymnasium",
    "sb3_contrib",
)
_LAYOUT = (
    "sts2_env.agents.adapters.integer",
    "sts2_env.agents.adapters.vector",
    "gymnasium",
    "sb3_contrib",
)
_TRANSITION = ("sts2_env.agents.adapters.transition",)
_TRANSITION_NAMES = (
    "SimState",
    "open_state",
    "clone_combat",
    "simulate",
    "RngCursor",
    "TransitionMeta",
    "TransitionOutcome",
    "TransitionResult",
)


def _package_parts(path: Path) -> list[str]:
    return list(path.relative_to(ROOT).parts[:-1])


def _resolve_from(path: Path, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    parts = _package_parts(path)
    drop = node.level - 1
    if drop:
        parts = parts[:-drop]
    if node.module:
        return ".".join([*parts, node.module])
    return ".".join(parts)


def _imported(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(path, node)
            if base:
                found.append(base)
            for alias in node.names:
                found.append(f"{base}.{alias.name}" if base else alias.name)
    return found


def _matches(module: str, banned: tuple[str, ...]) -> bool:
    return any(module == item or module.startswith(item + ".") for item in banned)


def test_agent_modules_do_not_import_hosts_or_commands() -> None:
    violations: list[str] = []
    for path in PACKAGE.rglob("*.py"):
        imported = _imported(path)
        relative = path.relative_to(PACKAGE).as_posix()
        outside_adapters = relative != "adapters" and not relative.startswith("adapters/")
        if outside_adapters:
            banned = _HOST_BANNED
            if path.name == "maskable_ppo.py":
                banned = _HOST_BANNED[:4]
            for module in imported:
                if _matches(module, banned):
                    violations.append(f"{relative} imports {module}")
        if path.name in {"integer.py", "vector.py", "__init__.py"} and "adapters" in relative:
            for module in imported:
                if _matches(module, ("sts2_env.agents.adapters._commands",)):
                    violations.append(f"{relative} imports {module}")
        if relative.startswith("policies/") and path.name != "maskable_ppo.py":
            for module in imported:
                if _matches(module, _LAYOUT):
                    violations.append(f"{relative} imports {module}")
        if relative.startswith("policies/") or relative in {"__init__.py", "adapters/__init__.py"}:
            for module in imported:
                if _matches(module, _TRANSITION):
                    violations.append(f"{relative} imports {module}")
    assert violations == []


def test_simulator_command_is_not_exported() -> None:
    assert "SimulatorCommand" not in agents.__all__
    assert "SimulatorCommand" not in adapters.__all__
    assert not hasattr(agents, "SimulatorCommand")
    assert not hasattr(adapters, "SimulatorCommand")


def test_transition_is_not_exported() -> None:
    for name in _TRANSITION_NAMES:
        assert name not in agents.__all__
        assert name not in adapters.__all__
        assert not hasattr(agents, name)
        assert not hasattr(adapters, name)
