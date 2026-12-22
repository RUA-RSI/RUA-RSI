"""The real RoboDojo robot for the live modes (online, rsi stage 2), on RUA-RSI's reality socket.

The agent's ``./py -m rua_rsi.harness.real_step`` talks to ``/tmp/reality.sock`` with the agent key, exactly as for
the other benchmarks (``rua_rsi.reality.server``: same messages, same answers). Behind the socket this bridge does not
run a simulator: it hands each call to the Isaac process on Windows as a file, ``<episode>/rpc/req_<n>.json``, and waits
for ``resp_<n>.json`` (``policy/deploy.py`` ``serve_live``). Only files cross between the two systems; the socket is a
unix socket inside WSL, bound into the agent's sandbox.

Calls run one at a time, in order. ``observe`` comes back as image files, which the bridge reads into arrays and
deletes. Every call is logged to ``trace.jsonl`` next to the socket (method, arguments, outcome, time).
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any

import numpy as np

AGENT_METHODS = {"observe", "state", "move_to", "move_delta", "move_both", "gripper", "open_gripper", "close_gripper",
                 "wait", "step_raw", "go_home", "info_public"}


class Bridge:
    def __init__(self, episode_dir: Path, socket_path: Path, agent_key: bytes, info: dict[str, Any],
                 trace_path: Path, call_timeout_s: float = 900.0) -> None:
        self.rpc = Path(episode_dir) / "rpc"
        self.rpc.mkdir(parents=True, exist_ok=True)
        self.sock = str(socket_path)
        self.key = agent_key
        self.info = info
        self.trace_path = Path(trace_path)
        self.timeout = call_timeout_s
        self.lock = threading.Lock()
        self.n = 0
        self.stop_event = threading.Event()
        self.listener: Listener | None = None
        self.calls = 0

    # ------------------------------------------------------------------ forwarding
    def forward(self, method: str, args: list, kwargs: dict) -> dict[str, Any]:
        if method not in AGENT_METHODS:
            return {"ok": False, "error": f"method {method!r} is not available"}
        if method == "info_public":
            return {"ok": True, "result": dict(self.info)}
        with self.lock:
            self.n += 1
            n = self.n
            req, resp_p = self.rpc / f"req_{n:05d}.json", self.rpc / f"resp_{n:05d}.json"
            tmp = self.rpc / f"req_{n:05d}.tmp"
            tmp.write_text(json.dumps({"method": method, "args": args, "kwargs": kwargs}))
            os.replace(tmp, req)
            t0, t_end = time.time(), time.time() + self.timeout
            resp = None
            while time.time() < t_end:
                if resp_p.exists():
                    try:
                        resp = json.loads(resp_p.read_text())
                        break
                    except ValueError:
                        pass
                time.sleep(0.01)
            if resp is None:
                resp = {"ok": False, "error": f"the real robot did not answer {method} within {self.timeout:.0f} s"}
            if method == "observe" and resp.get("ok"):
                resp["result"] = self._load_obs(resp["result"])
            self.calls += 1
            with open(self.trace_path, "a") as f:
                f.write(json.dumps({"n": n, "method": method, "args": args, "kwargs": kwargs, "ok": resp.get("ok"),
                                    "error": resp.get("error"), "wall_s": round(time.time() - t0, 3),
                                    "time": time.time()}, default=str) + "\n")
            return resp

    def _load_obs(self, res: dict[str, Any]) -> dict[str, Any]:
        from PIL import Image

        cams, dirs = {}, set()
        for alias, c in (res.get("cameras") or {}).items():
            rgb_p = self.rpc / c["rgb"]
            cams[alias] = {"rgb": np.asarray(Image.open(rgb_p).convert("RGB")),
                           "depth": np.load(self.rpc / c["depth"]) if c.get("depth") else None,
                           "calib": c["calib"]}
            dirs.add(rgb_p.parent)
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        return {"cameras": cams, "state": res.get("state")}

    # ------------------------------------------------------------------ socket
    def _handle(self, conn: Any) -> None:
        with conn:
            while not self.stop_event.is_set():
                try:
                    req = conn.recv()
                except (EOFError, OSError):
                    return
                resp = self.forward(req.get("method"), req.get("args") or [], req.get("kwargs") or {})
                try:
                    conn.send(resp)
                except (EOFError, OSError):
                    return

    def _accept(self) -> None:
        while not self.stop_event.is_set():
            try:
                conn = self.listener.accept()  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001  (closed listener or wrong key)
                if self.stop_event.is_set():
                    return
                continue
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def start(self) -> None:
        Path(self.sock).unlink(missing_ok=True)
        self.listener = Listener(self.sock, family="AF_UNIX", authkey=self.key)
        threading.Thread(target=self._accept, daemon=True).start()

    def stop(self) -> None:
        """No more calls: tell the Isaac process the live stage is over."""
        self.stop_event.set()
        try:
            self.listener.close()  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
        (self.rpc / "end.json").write_text(json.dumps({"time": time.time(), "calls": self.calls}))
