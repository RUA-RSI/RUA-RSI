"""Timestamped log of the agent's tool calls (``.tool_log.jsonl`` in the task folder).

The orchestrator turns it into a timeline: when the first world was built, how many times the
agent compared its world with reality, how many practice runs it did and how they went.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

LOG_NAME = ".tool_log.jsonl"


def log_tool(tool: str, **fields: Any) -> None:
    try:
        if os.environ.get("RUA_RSI_NO_TOOLLOG") or not Path("frames").is_dir():  # only the agent's own calls
            return
        with open(LOG_NAME, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "tool": tool, **fields}, default=str) + "\n")
    except Exception:  # noqa: BLE001  (logging must never break the agent's tool)
        pass


def read_log(ws: Path) -> list[dict[str, Any]]:
    p = Path(ws) / LOG_NAME
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
