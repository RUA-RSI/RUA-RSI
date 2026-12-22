"""Check that this machine can run SE3 trials (10-23): Python and packages, the station model, the sandbox, the agent CLI
and its credentials, and optionally a tiny live agent call and the station link.

    python -m rua_rsi.se3.doctor                                   # Python, packages, station model, sandbox
    python -m rua_rsi.se3.doctor --backend claude --auth bedrock   # + the CLI and its credentials
    python -m rua_rsi.se3.doctor --backend claude --auth bedrock --ping        # + one tiny live call (~$0.01-0.05)
    python -m rua_rsi.se3.doctor --io remote:localhost:7071:link.key           # + read the station once (no motion)

Exit code 0 when every requested check passes.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

OK, BAD, WARN = "ok  ", "FAIL", "warn"
DEFAULT_MODEL = {("claude", "bedrock"): "us.anthropic.claude-opus-5-5", ("claude", "subscription"): "claude-opus-5-5",
                 ("claude", "api_key"): "claude-opus-5-5", ("codex", "bedrock"): "openai.gpt-6-astra",
                 ("codex", "subscription"): "gpt-6-astra", ("codex", "api_key"): "gpt-6-astra"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.doctor")
    ap.add_argument("--backend", choices=("claude", "codex", "local"))
    ap.add_argument("--auth", default="bedrock")
    ap.add_argument("--model")
    ap.add_argument("--endpoint")
    ap.add_argument("--sandbox", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--ping", action="store_true", help="one tiny live agent call through the same CLI, auth and sandbox")
    ap.add_argument("--io", help="station link to read once, e.g. remote:localhost:7071:link.key (no motion)")
    a = ap.parse_args(argv)
    fails = 0

    def report(status: str, what: str, detail: str = "") -> None:
        nonlocal fails
        fails += status == BAD
        print(f"[{status}] {what}" + (f": {detail}" if detail else ""), flush=True)

    # 1. Python and packages
    v = sys.version_info
    report(OK if (3, 10) <= v[:2] <= (3, 14) else BAD, "python", f"{platform.python_version()} on {platform.system()} "
           f"{platform.machine()} (tested: 3.12 and 3.14 on Linux)")
    for mod, pip in (("numpy", "numpy"), ("scipy", "scipy"), ("mujoco", "mujoco"), ("PIL", "pillow"), ("imageio", "imageio"),
                     ("imageio_ffmpeg", "imageio-ffmpeg")):
        try:
            m = importlib.import_module(mod)
            report(OK, f"package {pip}", getattr(m, "__version__", "?"))
        except Exception as exc:  # noqa: BLE001
            report(BAD if mod != "imageio_ffmpeg" else WARN, f"package {pip}",
                   f"{exc} -> pip install -r requirements.txt" + (" (only the trial video needs it)" if mod == "imageio_ffmpeg" else ""))

    # 2. the station model (IK and FK run on it on the RUA-RSI side)
    try:
        import mujoco

        from . import station
        top = {"pos": [0.5, -0.3, 1.0], "quat_wxyz_optical": [0.0, 1.0, 0.0, 0.0]}   # any pose: only compiling is checked
        spec, model = station.compile_model(None, "", True, top)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        report(OK, "station model", f"{model.nq} joints, {model.nbody} bodies (MuJoCo {mujoco.__version__})")
        del spec
    except Exception as exc:  # noqa: BLE001
        report(BAD, "station model", repr(exc)[:300])

    # 3. sandbox
    from .run_real import sandbox_works
    works = sandbox_works()
    if a.sandbox == "on" and not works:
        report(BAD, "sandbox", "--sandbox on, but bubblewrap is missing or cannot run (apt install bubblewrap; on Ubuntu 24.04 "
               "unprivileged user namespaces may be blocked by AppArmor) -> use --sandbox off")
    else:
        use = a.sandbox == "on" or (a.sandbox == "auto" and works)
        report(OK if use or a.sandbox == "off" else WARN, "sandbox",
               "bubblewrap works; the agent runs isolated" if use else
               "the agent will run without the outer sandbox, in its workspace (fine on the station; Linux-only feature)")

    # 4. agent CLI and credentials
    b = None
    if a.backend:
        from ..backends import BackendError, get_backend
        model = a.model or DEFAULT_MODEL.get((a.backend, a.auth))
        kw = {"auth": a.auth if a.backend != "local" else "none", "model": model, "timeout_s": 180, "effort": None}
        if a.backend == "local":
            kw["endpoint"] = a.endpoint
        use_sb = a.sandbox == "on" or (a.sandbox == "auto" and works)
        if a.backend == "codex":
            kw["sandbox"] = os.environ.get("RUA_RSI_CODEX_SANDBOX") or ("danger-full-access" if use_sb else "workspace-write")
        try:
            b = get_backend(a.backend, **kw)
            if a.backend != "local":
                path = b.resolve_binary()
                import subprocess
                ver = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
                report(OK, f"{a.backend} CLI", f"{path} ({ver})")
            b.build_env(sandboxed=use_sb)
            report(OK, f"{a.backend}/{a.auth} credentials", f"present (model {model})")
        except BackendError as exc:
            report(BAD, f"{a.backend}/{a.auth}", str(exc))
            b = None
        except Exception as exc:  # noqa: BLE001
            report(BAD, f"{a.backend}/{a.auth}", repr(exc)[:300])
            b = None
        if a.ping and b is not None:
            from ..harness.workspace import write_py_wrapper
            from ..sandbox import SandboxSpec
            tmp = Path(tempfile.mkdtemp(prefix="wrsi_doctor_"))
            ws, meta = tmp / "ws", tmp / "meta"
            ws.mkdir()
            write_py_wrapper(ws)
            if a.backend == "codex":
                b.extra_args = list(getattr(b, "extra_args", []) or []) + ["-c", "sandbox_workspace_write.network_access=true"]
            prompt = ("Run this shell command in the current folder: ./py -c \"print(6*7)\" . Then reply with exactly the "
                      "number it printed and nothing else.")
            t0 = time.time()
            try:
                res = b.run(prompt, ws, log_path=meta / "events.jsonl", meta_dir=meta, sandbox=SandboxSpec.default() if use_sb else None)
                good = res.ok and "42" in (res.final_message or "")
                report(OK if good else BAD, "live agent call", f"{time.time() - t0:.0f} s, reply {res.final_message.strip()[:60]!r}, "
                       f"cost {res.cost_usd}" + ("" if good else f", error {str(res.error)[:200]} (log {meta})"))
            except Exception as exc:  # noqa: BLE001
                report(BAD, "live agent call", repr(exc)[:300])
            if fails == 0:
                shutil.rmtree(tmp, ignore_errors=True)

    # 5. the station link (read once, no motion)
    if a.io:
        try:
            from .station_reality import make_io
            io = make_io(a.io)
            st = io.read()
            imgs = io.images()
            shapes = {k: tuple(getattr(v, "shape", ())) for k, v in (imgs or {}).items()}
            joints = {arm: [round(float(x), 3) for x in st[arm]["q"]] + [round(float(st[arm]["g"]), 2)] for arm in ("left", "right")}
            report(OK, "station link", f"joints + gripper {json.dumps(joints)}; cameras {shapes}")
            for arm in ("left", "right"):
                if len(st[arm]["q"]) != 6:
                    report(BAD, f"{arm} joints", f"expected 6 joint angles, got {len(st[arm]['q'])}")
            want = {"topdown", "wrist_left", "wrist_right"}
            if not want <= set(shapes):
                report(BAD, "cameras", f"expected {sorted(want)}, got {sorted(shapes)}")
            io.close()
        except Exception as exc:  # noqa: BLE001
            report(BAD, "station link", repr(exc)[:300])

    print("all checks passed" if fails == 0 else f"{fails} check(s) failed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
