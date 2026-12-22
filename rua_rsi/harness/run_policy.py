"""Execute an agent-written ``policy.py`` against a robot API, in its own process.

The policy must define ``run(robot)``. It only receives a ``RobotClient`` holding the *agent* key,
so it cannot call evaluator methods. A static check rejects imports of the simulator stack.

    python -m rua_rsi.harness.run_policy --policy ws/policy.py --socket /tmp/x.sock --key-file a.key
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

FORBIDDEN_MODULES = {"libero", "robosuite", "mujoco", "dm_control", "rua_rsi.reality.libero_env", "rua_rsi.reality.server"}


def check_policy_source(src: str) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems = []
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for n in names:
            if any(n == m or n.startswith(m + ".") for m in FORBIDDEN_MODULES):
                problems.append(f"forbidden import: {n}")
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in {"__import__", "exec", "eval"}:
            problems.append(f"forbidden call: {node.func.id}")  # type: ignore[attr-defined]
    has_run = any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body)
    if not has_run:
        problems.append("policy.py must define run(robot)")
    return problems


def _library_imports(src: str, here: Path, root: Path) -> list[Path]:
    """Files under root/library that importing this source would execute (absolute and relative imports)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    mods: list[str] = []
    pkg = ".".join(here.parent.relative_to(root).parts) if here.is_relative_to(root) else ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:  # relative import inside the library package
                parts = pkg.split(".") if pkg else []
                parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join(parts + ([base] if base else []))
            mods.append(base)
            mods += [f"{base}.{a.name}" for a in node.names if a.name != "*"]
    files: list[Path] = []
    for m in mods:
        if not (m == "library" or m.startswith("library.")):
            continue
        parts = m.split(".")
        for i in range(1, len(parts) + 1):  # every package on the way is executed too
            stem = root.joinpath(*parts[:i])
            for cand in (stem.with_suffix(".py"), stem / "__init__.py"):
                if cand.is_file() and cand not in files:
                    files.append(cand)
    return files


def library_problems(policy_path: Path) -> list[str]:
    """Check the library modules the policy can actually import (transitively), not the whole library:
    world-building routines that the policy never imports may use the simulator."""
    root = policy_path.parent
    todo, seen, problems = _library_imports(policy_path.read_text(), policy_path, root), set(), []
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        src = f.read_text(errors="ignore")
        problems += [f"{f.relative_to(root)}: {q}" for q in check_policy_source(src) if "must define run" not in q]
        todo += _library_imports(src, f, root)
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--result", required=True)
    a = ap.parse_args(argv)

    from ..reality.client import BudgetExceeded, RobotClient

    policy_path = Path(a.policy).resolve()
    result: dict = {"policy": str(policy_path)}
    problems = check_policy_source(policy_path.read_text())
    # library modules the policy imports (transitively) get the same check (they do not need run()).
    problems += library_problems(policy_path)
    if problems:
        result.update(status="rejected", problems=problems)
        Path(a.result).write_text(json.dumps(result, indent=1))
        sys.exit(2)

    sys.path.insert(0, str(policy_path.parent))
    spec = importlib.util.spec_from_file_location("agent_policy", policy_path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    robot = RobotClient(a.socket, Path(a.key_file).read_bytes())
    t0 = time.time()
    try:
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        ret = module.run(robot)
        result.update(status="finished", returned=repr(ret)[:500])
    except BudgetExceeded as exc:
        result.update(status="budget_exhausted", error=str(exc))
    except Exception as exc:  # noqa: BLE001
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc(limit=6))
    finally:
        result["wall_s"] = round(time.time() - t0, 2)
        try:
            result["final_state"] = robot.state()
        except Exception:  # noqa: BLE001
            pass
        robot.close()
    Path(a.result).write_text(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
