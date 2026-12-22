"""StationIO for the SE3 bimanual YAM station: the only piece SE3 has to fill in (about 40 lines on top of the station SDK).

``rua_rsi.se3.robot_real.SE3Robot`` does everything else (the robot API the harness uses, Cartesian moves, IK on i2rt's
YAM model, joint-rate limits, the safety envelope, step counting, logging). It talks to the station only through these
four methods. Units and conventions are the station's own, as in the recordings (``robodojo-task-17/34.rrd``):

* joints: the six YAM joint angles in radians, in the order joint1..joint6, exactly as ``/arms/<arm>/position``;
* gripper: ``gripper_pos`` on the station's 0..1 scale (0 closed, 1 open), as ``/arms/<arm>/gripper_pos``;
* world frame: the left arm's base; the right arm's base at y = -0.61 m (the station description in the recording);
* images: RGB uint8, 360 x 640, from the topdown and the two wrist D405s (the ``/0`` colour streams).

Use it with ``--io station:station_io_template:StationIO`` (any ``module:Class`` on PYTHONPATH works).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

ARMS = ("left", "right")
CAMERAS = ("topdown", "wrist_left", "wrist_right")


class StationIO:
    def __init__(self) -> None:
        # TODO(SE3): connect to the station endpoint, take the control lease with authority user_autonomous and switch the
        # arms to the policy status layer (not teleop). Keep the station's own safety layer and e-stop active.
        self.client = None
        raise NotImplementedError("fill in StationIO with the SE3 station SDK")

    def read(self) -> dict[str, Any]:
        """Latest joint state: {"left": {"q": [6 floats, rad], "g": 0..1}, "right": {...}}."""
        # TODO(SE3): e.g. s = self.client.arm_state(arm); return {arm: {"q": list(s.position), "g": float(s.gripper_pos)}}
        raise NotImplementedError

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        """Move both arms to joint targets over ``duration_s`` (0.05 s) and return when that time is up.

        ``targets = {"left": {"q": [6], "g": 0..1}, "right": {...}}``. Interpolate linearly from the current command to the
        target at the station's control rate (100 Hz: five ticks per call) and block until the five ticks are sent. The
        adapter has already clamped joint changes to <= 0.12 rad per call (times the speed factor) and checked the workspace.
        """
        t_end = time.monotonic() + duration_s
        # TODO(SE3): send position targets (joint1..6 + gripper_pos) for both arms, e.g. self.client.set_joint_targets(...)
        while time.monotonic() < t_end:
            time.sleep(0.001)
        raise NotImplementedError

    def images(self) -> dict[str, np.ndarray]:
        """Latest RGB frames: {"topdown": HxWx3 uint8, "wrist_left": ..., "wrist_right": ...}, 360 x 640."""
        # TODO(SE3): grab the newest colour frame of each D405 (decode the JPEG if the SDK returns one)
        raise NotImplementedError

    def close(self) -> None:
        # TODO(SE3): release the lease; leave the arms holding position
        pass
