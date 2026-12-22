"""Critic for meta-harness proposals (10-20): another model flags what is specific to the training tasks (RRSI-style veto).

The proposer's change (a unified diff of harness.md and the skills) goes to a different model than the proposer, which
lists every added rule or code path that names particular objects, scenes, tasks or positions, or that tailors to the
simulator rather than to the robot. The proposer then gets one chance to remove or generalize them.
"""

from __future__ import annotations

import json
import os
import random
import re
import urllib.request
from pathlib import Path

PROMPT = """You review a change to a *general* harness for a robot agent: `harness.md` (a procedure the agent reads before
every task) and `library/skills/*.py` (functions its scripts import). The harness is used on tasks, objects and scenes it has
never seen, on a real robot. The change was written by another agent from the records of a few training tasks in simulation.

Flag every ADDED line or block that would not generalize:
- it names particular objects, products or fixtures of the training tasks (e.g. a specific item or brand, "the wine rack",
  "the ketchup"), particular scenes, layouts, instructions or tasks, or hard-codes positions, sizes or coordinates of them;
- it is a recipe for one training task dressed as a rule (a fix that only makes sense for one object or scene);
- it tailors to the simulator or its success check rather than to the robot (e.g. tolerances tuned to pass a checker).
Do NOT flag general procedures, checks, perception or motion utilities, rules stated for broad categories (containers, drawers,
elongated objects, round objects, objects wider than the gripper) or robot/camera conventions.

Answer with JSON only: {"flags": [{"quote": "<the added text, at most 160 characters>", "why": "<one short sentence>"}]}
Use an empty list when nothing should be flagged.

THE CHANGE:
"""


def _key() -> str | None:
    if os.environ.get("RUA_RSI_CRITIC_API_KEY"):
        return os.environ["RUA_RSI_CRITIC_API_KEY"]
    f = os.environ.get("RUA_RSI_CRITIC_API_KEY_FILE") or os.environ.get("RUA_RSI_LOCAL_API_KEY_FILE")
    if f and Path(f).exists():
        keys = [k.strip() for k in Path(f).read_text().splitlines() if k.strip() and not k.startswith("#")]
        return random.choice(keys) if keys else None
    return None


def has_key() -> bool:
    return _key() is not None


def critique(diff: str, model: str | None = None, endpoint: str | None = None, timeout: float = 600.0) -> dict:
    """Return {"flags": [...], "ok": bool, "error": str | None}. Never raises: a failed call lets the proposal through, and the
    caller writes it to the log and to the version's meta.json (``critic``)."""
    model = model or os.environ.get("RUA_RSI_CRITIC_MODEL", "gemini-4-argon")
    endpoint = (endpoint or os.environ.get("RUA_RSI_CRITIC_ENDPOINT", "https://generativelanguage.googleapis.com/v1beta/openai")).rstrip("/")
    key = _key()
    if not key:
        return {"flags": [], "ok": False, "error": "no critic API key"}
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT + diff[:120000]}]}
    req = urllib.request.Request(endpoint + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read().decode())
            text = out["choices"][0]["message"]["content"] or ""
            m = re.search(r"\{.*\}", text, re.S)
            flags = json.loads(m.group(0)).get("flags", []) if m else []
            return {"flags": [f for f in flags if isinstance(f, dict) and f.get("quote")][:30], "ok": True, "error": None}
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            import time

            time.sleep(20 * (attempt + 1))
    return {"flags": [], "ok": False, "error": err[:300]}
