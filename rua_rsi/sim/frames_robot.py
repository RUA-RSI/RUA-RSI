"""A robot that only replays saved frames (10-20): ``observe()`` returns ``<camera>_<tag>.png`` / ``_depth.npy`` /
``_calib.json`` from a folder (e.g. written by ``rua_rsi.sim.render``), so perception code that takes ``robot`` can be
tested on renders from another simulator. Motion calls raise.

    from rua_rsi.sim.frames_robot import FramesRobot
    r = FramesRobot("renders", "b3")
    print(measure(r, (0.1, 0.0), 0.08))          # any skill that only observes
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class FramesRobot:
    def __init__(self, folder: str | Path, tag: str) -> None:
        self.dir, self.tag = Path(folder), tag

    def observe(self) -> dict[str, Any]:
        from PIL import Image

        cams = {}
        for png in sorted(self.dir.glob(f"*_{self.tag}.png")):
            cam = png.name[: -len(f"_{self.tag}.png")]
            cams[cam] = {"rgb": np.asarray(Image.open(png).convert("RGB")), "depth": np.load(self.dir / f"{cam}_{self.tag}_depth.npy"),
                         "calib": json.loads((self.dir / f"{cam}_{self.tag}_calib.json").read_text())}
        return {"cameras": cams, "state": self.state()}

    def state(self) -> dict[str, Any]:
        p = self.dir / f"state_{self.tag}.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def pixel_to_world(self, camera: str, u: float, v: float) -> Any:
        from ..perception import pixel_to_world_from_maps

        c = self.observe()["cameras"][camera]
        return pixel_to_world_from_maps(c["calib"], c["depth"], u, v)

    def world_to_pixel(self, camera: str, xyz: Any) -> Any:
        from ..perception import world_to_pixel

        return world_to_pixel(self.observe()["cameras"][camera]["calib"], xyz)

    def __getattr__(self, name: str) -> Any:
        def no_motion(*a: Any, **k: Any) -> Any:
            raise RuntimeError(f"FramesRobot replays frames only; {name}() is not available")
        return no_motion
