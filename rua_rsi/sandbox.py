"""Run the coding agent in a bubblewrap sandbox so the benchmark is physically out of reach.

Inside the sandbox the agent sees:
  * its task folder, mounted at ``/workspace`` (the host path, which names the run, is never shown);
  * the system (``/usr``, ``/etc``, ...) read-only, GPUs (``/dev``) for rendering its own world;
  * read-only: the Python venv, the ``rua_rsi`` package source, and the agent CLIs;
  * a private, empty ``/tmp`` and an empty ``$HOME``, plus a per-run config dir for the CLI.
Everything else that could leak the task is hidden behind empty tmpfs mounts: the data disk
(LIBERO checkout with BDDL/init-state files and assets, other runs' results and logs, other
people's datasets), ``/home`` (caches, the CLIs' own histories), ``/tmp`` (the reality socket),
``/mnt``, ``/srv``, and the systemd user bus (``/run/user``, ``/dev/shm``: ``systemd-run --user`` would run commands on
the host). Network stays on only for the agent CLI itself (it reaches the model APIs); every other sandboxed run (policy,
practice, checks) gets no network, so host loopback services are out of its reach.

    rua-rsi sandbox-check      # prints what an agent can and cannot see
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

INNER_WS = "/workspace"
DEFAULT_HIDE = ("/opt", "/home", "/tmp", "/mnt", "/media", "/srv", "/var/tmp", "/data", "/root")
# mounted over after the rest: the systemd user bus and shared memory (escape to the host through `systemd-run --user`)
HIDE_LATE = ("/run/user", "/dev/shm")
ENV_UNSET = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")


def _package_dir() -> Path:
    import rua_rsi

    return Path(rua_rsi.__file__).resolve().parent


def _cli_dirs() -> list[str]:
    """Directories that hold the agent CLIs (following symlinks), e.g. ~/.local, ~/.codex/packages."""
    home = Path.home()
    out = {str(home / ".local")}
    for name in ("claude", "codex"):
        p = os.environ.get(f"RUA_RSI_{name.upper()}_BIN") or shutil.which(name) or shutil.which(name, path=str(home / ".local/bin"))
        p = shutil.which(p) if p and not os.path.isabs(p) else p
        if p:
            real = Path(os.path.realpath(p))
            if str(real).startswith(str(home / ".codex")):
                out.add(str(home / ".codex" / "packages"))
            elif not str(real).startswith("/usr"):
                # a packaged CLI (<pkg>/bin/codex next to <pkg>/codex-resources, ...) needs its whole package
                out.add(str(real.parent.parent if real.parent.name == "bin" else real.parent))
            try:   # an npm-installed CLI is a node script: node itself must be visible too (e.g. under ~/.nvm)
                head = real.read_bytes()[:128]
            except OSError:
                head = b""
            node = shutil.which("node") if b"node" in head else None
            if node and not os.path.realpath(node).startswith("/usr"):
                out.add(str(Path(os.path.realpath(node)).parent.parent))
    return sorted(out)


@dataclass
class SandboxSpec:
    hide: list[str] = field(default_factory=lambda: [p for p in DEFAULT_HIDE if os.path.isdir(p)])
    expose_ro: list[str] = field(default_factory=list)
    home: str = field(default_factory=lambda: str(Path.home()))
    inner_ws: str = INNER_WS
    hide_after_expose: list[str] = field(default_factory=list)
    extra_ro: list[tuple[str, str]] = field(default_factory=list)  # e.g. the reality socket for live stages

    @classmethod
    def default(cls) -> "SandboxSpec":
        expose = [sys.prefix, str(_package_dir())] + _cli_dirs()
        rc_py = os.environ.get("RUA_RSI_RC_PRACTICE_PYTHON")   # RoboCasa practice (rua_rsi.world.pandaomron)
        if rc_py and os.path.exists(rc_py):
            # the venv itself (its bin/python may link to a system interpreter, so resolve() alone misses the venv), the
            # interpreter it links to, and the sources of editable installs next to the venv (robosuite, robocasa)
            venv = Path(os.path.abspath(rc_py)).parent.parent
            expose += [str(venv), str(Path(os.path.realpath(rc_py)).parent.parent)]
            if (venv.parent / "src").is_dir():
                expose.append(str(venv.parent / "src"))
        bp = os.environ.get("RUA_RSI_BLENDER_PYTHON") or str(Path(sys.prefix).resolve().parent.parent / "envs" / "blender" / "bin" / "python")
        if bp and os.path.exists(bp):  # the Blender simulator API (rua_rsi.sim.render): its env and base interpreter
            expose += [str(Path(bp).parent.parent), str(Path(os.path.realpath(bp)).parent.parent)]
        # DNS: WSL can make /etc/resolv.conf a link into /mnt/wsl, which the sandbox hides; expose that one file
        resolv = os.path.realpath("/etc/resolv.conf")
        if resolv != "/etc/resolv.conf" and os.path.isfile(resolv):
            expose.append(resolv)
        spec = cls(expose_ro=[p for p in dict.fromkeys(expose) if os.path.exists(p)])
        # Task-definition packages inside the venv (the BDDL language ships example task files).
        import sysconfig

        site = Path(sysconfig.get_paths()["purelib"])
        spec.hide_after_expose = [str(site / d) for d in ("bddl", "libero") if (site / d).is_dir()]
        hidden_se3 = _package_dir() / "se3" / "hidden"   # the SE3 station's real scenes and checks
        if hidden_se3.is_dir():
            spec.hide_after_expose.append(str(hidden_se3))
        st = os.environ.get("RUA_RSI_FRANKA_STATION")   # the Franka station config, read by the agent's world
        if st and os.path.isfile(st):
            spec.extra_ro.append((os.path.realpath(st), os.path.abspath(st)))
        return spec

    def available(self) -> bool:
        return shutil.which("bwrap") is not None

    def prefix(self, host_ws: Path, rw_binds: list[tuple[str, str]] = (), ro_binds: list[tuple[str, str]] = (),
               network: bool = False) -> list[str]:
        """``bwrap ... --`` arguments; append the command to run inside. ``network``: share the host's network (only
        the agent CLI needs it, for the model API); otherwise the sandbox has its own, empty network namespace."""
        if not self.available():
            raise RuntimeError("bubblewrap (bwrap) is not installed; install it or run with --no-sandbox")
        cmd = ["bwrap", "--die-with-parent", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-cgroup-try"]
        if not network:
            cmd.append("--unshare-net")
        # bwrap starts from an empty root; re-create it entry by entry so new mount points
        # (/workspace) can be made, hidden directories start empty, and the rest is read-only.
        hidden = {h.rstrip("/") for h in self.hide}
        for name in sorted(os.listdir("/")):
            path = "/" + name
            if path in ("/dev", "/proc") or path == self.inner_ws:
                continue
            if os.path.islink(path):
                cmd += ["--symlink", os.readlink(path), path]
            elif path in hidden:
                continue  # added below as an empty tmpfs
            elif os.path.isdir(path):
                cmd += ["--ro-bind", path, path]
        cmd += ["--dev-bind", "/dev", "/dev", "--proc", "/proc"]
        for h in self.hide:
            cmd += ["--tmpfs", h]
        for p in self.expose_ro:
            cmd += ["--ro-bind", p, p]
        for p in self.hide_after_expose:
            cmd += ["--tmpfs", p]
        for p in HIDE_LATE:
            if os.path.isdir(p):
                cmd += ["--tmpfs", p]
        cmd += ["--dir", self.home]
        for src, dst in rw_binds:
            cmd += ["--bind", src, dst]
        for src, dst in list(ro_binds) + list(self.extra_ro):
            cmd += ["--ro-bind", src, dst]
        for key in leaky_env_keys(os.environ) + list(ENV_UNSET):
            cmd += ["--unsetenv", key]
        cmd += ["--bind", str(host_ws), self.inner_ws, "--chdir", self.inner_ws, "--setenv", "HOME", self.home,
                "--setenv", "PWD", self.inner_ws, "--"]
        return cmd


LEAKY_ENV = re.compile(r"libero|robosuite|robocasa|robotwin|bddl|/runs/|batch_|matrix_", re.I)


def leaky_env_keys(env: "os._Environ[str] | dict[str, str]") -> list[str]:
    """Variables whose name or value would tell the agent the benchmark, suite or run location."""
    return sorted(k for k, v in env.items() if LEAKY_ENV.search(k) or LEAKY_ENV.search(v or "") or k == "OLDPWD")


CHECK_SCRIPT = r"""
import os, json
hits = []
for root in ("/", ):
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath.startswith(("/proc", "/sys", "/dev", "/usr/share/doc")):
            dirnames[:] = []
            continue
        if "libero" in dirpath.lower() or "stable_hope_objects" in dirpath or "/runs/" in dirpath:
            hits.append(dirpath)
            dirnames[:] = []
            continue
        for f in filenames:
            if f.endswith((".bddl", ".pruned_init")) or f in ("admin.key", "agent.key"):
                hits.append(os.path.join(dirpath, f))
try:
    import libero  # noqa: F401
    libero_import = "importable (BAD)"
except Exception as e:
    libero_import = "not importable: " + type(e).__name__
import rua_rsi
print(json.dumps({
    "cwd": os.getcwd(), "home": os.path.expanduser("~"), "home_listing": sorted(os.listdir(os.path.expanduser("~"))),
    "workspace_listing": sorted(os.listdir(".")), "tmp_listing": sorted(os.listdir("/tmp")),
    "opt_listing": sorted(os.listdir("/opt")) if os.path.isdir("/opt") else None,
    "task_files_visible": hits[:20], "n_task_files_visible": len(hits),
    "libero": libero_import, "rua_rsi_pkg": os.path.dirname(rua_rsi.__file__),
}, indent=1))
"""


def check(host_ws: Path | None = None) -> str:
    """Run a probe inside the sandbox and return its JSON report."""
    import subprocess
    import tempfile

    spec = SandboxSpec.default()
    with tempfile.TemporaryDirectory(prefix="wrsi_sbx_") as tmp:
        ws = Path(host_ws or tmp)
        (ws / "frames").mkdir(exist_ok=True)
        out = subprocess.run(spec.prefix(ws) + [sys.executable, "-c", CHECK_SCRIPT], capture_output=True, text=True, timeout=600)
        return out.stdout + (out.stderr[-2000:] if out.returncode else "")
