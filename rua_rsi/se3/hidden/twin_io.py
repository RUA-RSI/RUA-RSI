"""StationIO on the hand-built twin of the recorded scene (evaluator only, hidden from agents).

The twin was built from the whole recording, so it is never an input to RUA-RSI; it serves only as a held-out stand-in
for the station when choosing which hand-over to send (``io = twin:<task>``): the agent's plan and harness run on it through
the same adapter as on the station, and the twin's RoboDojo-style check (over-presses fail; pieces on the target peg) judges.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import station
from ..sim import SE3Sim
from . import tasks

ARMS = station.ARMS
DT = 0.05


class TwinIO:
    def __init__(self, task: str, seed: int = 0, frames: str | Path | None = None) -> None:
        self.task = tasks.make(task, seed)
        home = None
        if frames and (Path(frames) / "state_t0.json").exists():
            st = json.loads((Path(frames) / "state_t0.json").read_text())
            home = {a: st[a]["joints"] for a in ARMS}
        self.sim = SE3Sim(self.task.add_objects, max_steps=10 ** 7, record_every=0, on_step=self.task.update,
                          home_q=home, seed=seed, depth=False)
        self.task.bind(self.sim)
        self.judged = True
        self.check_error = None

    @property
    def first_success_step(self) -> int | None:
        return self.task.first_success_step

    def details(self) -> dict[str, Any]:
        return self.task.details()

    def read(self) -> dict[str, Any]:
        s = self.sim
        return {a: {"q": [float(x) for x in s.data.qpos[s.qadr[a]]],
                    "g": float(np.mean(s.data.qpos[s.gadr[a]]) / station.GRIP_MAX)} for a in ARMS}

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        s = self.sim
        for a in ARMS:
            s.q_cmd[a] = np.asarray(targets[a]["q"], dtype=float); s.g_cmd[a] = float(targets[a]["g"])
        for _ in range(max(1, int(round(duration_s / DT)))):
            s.control_step()

    def images(self) -> dict[str, np.ndarray]:
        return {c: self.sim.render(c) for c in station.CAMERAS}
