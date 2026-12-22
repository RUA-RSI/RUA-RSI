"""Run the station remotely: SE3 serves its StationIO on the station PC; RUA-RSI (adapter + live agent) runs elsewhere.

On the station PC (only StationIO and this file are needed there):
    python -m rua_rsi.se3.station_link serve --io station:station_io_template:StationIO --port 7071 --key-file link.key
On the RUA-RSI side (through an SSH tunnel or VPN to that port):
    python -m rua_rsi.se3.run_real trial ... --io remote:localhost:7071:link.key

Three calls cross the link: ``read``, ``command`` (one 0.05 s control step; the station side does the timing) and
``images``. The link is authenticated with a shared key (``multiprocessing.connection``, HMAC); keep the port closed to
the internet and tunnel it. If the link drops, the station side stops sending commands and the arms hold position.
"""

from __future__ import annotations

import argparse
import os
import sys
import secrets
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

import numpy as np

EXTRA_CALLS = ("end_episode", "session_status")   # served when the StationIO has them (SE3SdkIO)


class RemoteIO:
    def __init__(self, host: str, port: int, key_file: str) -> None:
        self.conn = Client((host, int(port)), authkey=Path(key_file).read_bytes().strip())

    def _call(self, name: str, *args: Any) -> Any:
        self.conn.send((name, args))
        ok, val = self.conn.recv()
        if not ok:
            raise RuntimeError(f"station: {val}")
        return val

    def read(self) -> dict[str, Any]:
        return self._call("read")

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        self._call("command", targets, duration_s)

    def images(self) -> dict[str, np.ndarray]:
        return self._call("images")

    def close(self) -> None:
        try:
            self._call("close")
        finally:
            self.conn.close()


def serve(a: argparse.Namespace) -> None:
    from .station_reality import make_io

    key = Path(a.key_file)
    if not key.exists():
        key.write_bytes(secrets.token_hex(32).encode()); key.chmod(0o600)
        print(f"wrote a new key to {key}; copy it to the RUA-RSI side")
    io = make_io(a.io)
    with Listener((a.host, a.port), authkey=key.read_bytes().strip()) as ln:
        print(f"serving {a.io} on {a.host}:{a.port}", flush=True)
        while True:
            try:
                conn = ln.accept()
            except (EOFError, ConnectionError, OSError) as exc:   # a port probe or a client with the wrong key
                print(f"refused a connection: {type(exc).__name__}", flush=True)
                continue
            print("client connected", flush=True)
            try:
                while True:
                    name, args = conn.recv()
                    try:
                        if name == "close":
                            conn.send((True, None)); break
                        if name not in ("read", "command", "images") and not (name in EXTRA_CALLS and hasattr(io, name)):
                            raise ValueError(f"unknown call {name}")
                        conn.send((True, getattr(io, name)(*args)))
                    except Exception as exc:  # noqa: BLE001
                        conn.send((False, f"{type(exc).__name__}: {exc}"))
            except (EOFError, ConnectionError):
                pass
            finally:
                conn.close()
                print("client gone; arms hold position", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.station_link")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--io", required=True); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=7071)
    s.add_argument("--key-file", default="link.key")
    a = ap.parse_args(argv)
    if sys.platform.startswith("linux") and str(getattr(a, "io", "")).startswith(("sim:", "twin:")):
        os.environ.setdefault("MUJOCO_GL", "egl")   # a simulated stand-in renders headless
    serve(a)


if __name__ == "__main__":
    main()
