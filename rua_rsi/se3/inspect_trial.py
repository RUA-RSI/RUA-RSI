"""What a station trial sent and how the arms responded: ``python -m rua_rsi.se3.inspect_trial trials/<trial>``.

Reads the trial folder (``commands.jsonl``, ``workspace/real/log.jsonl``, ``se3_link.log`` and, from runs with the
session logs, ``se3_chunks.jsonl`` / ``se3_obs.jsonl``) and prints:
  * how the episode ended (the station / relay messages);
  * per agent script: time, commands, which arm moved, tool point start -> end, lowest tool point, closest joint limit;
  * per joint: the closest the commands came to the YAM joint limits (the station model's ranges, the same as the SDK's
    ``yam_kinematics.xml``);
  * speed: the joint jump each command asks for (reached 0.05 s later) and the measured joint speed;
  * idle periods (no commands while the agent thinks; the arms hold their last target) and where the arms were held;
  * the commands of the last seconds before the episode ended;
  * motor temperatures and torques, when the station reported them (``se3_obs.jsonl``).
Writes ``commands_decoded.csv`` next to the logs: every command with its script, the tool points (forward kinematics),
the closest joint limit and the jump.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
from pathlib import Path

import numpy as np

ARMS = ("left", "right")
MODEL = Path(__file__).resolve().parent / "assets" / "yam_station" / "yam_station.xml"
LINKS = ("link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right", "camera")


def _hms(t: float) -> str:
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-4]


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def not_following(rows: list[dict], arm: str, gap_min: float = 0.1, still: float = 0.003, min_s: float = 3.0) -> list[tuple]:
    """Stretches where the commands ran ahead of the arm (gap > gap_min rad) while the measured joints stood still: pressing
    against an object (the tool point low, at contact) or the station holding the arm (often in mid-air)."""
    Q = np.array([r["q"][arm] for r in rows]); C = np.array([r["cmd"][arm] for r in rows]); T = np.array([r["t"] for r in rows])
    gap = np.abs(C - Q).max(axis=1); dq = np.r_[0.0, np.abs(np.diff(Q, axis=0)).max(axis=1)]
    bad = (gap > gap_min) & (dq < still)
    out, i = [], 0
    while i < len(rows):
        if bad[i]:
            j = i
            while j + 1 < len(rows) and (bad[j + 1] or (dq[j + 1] < still and gap[j + 1] > 0.03)):
                j += 1
            if T[j] - T[i] >= min_s:
                out.append((i, j, float(gap[i:j + 1].max()), float(np.abs(Q[j] - Q[i]).max())))
            i = j + 1
        else:
            i += 1
    return out


class Kin:
    def __init__(self) -> None:
        import mujoco

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(MODEL)); self.d = mujoco.MjData(self.m)
        self.adr = {a: [self.m.joint(f"{a}_joint{i}").qposadr[0] for i in range(1, 7)] for a in ARMS}
        self.rng = {a: [tuple(float(v) for v in self.m.jnt_range[self.m.joint(f"{a}_joint{i}").id]) for i in range(1, 7)] for a in ARMS}
        self.bodies = {a: [self.m.body(f"{a}_{b}").id for b in LINKS] for a in ARMS}

    def fk(self, q: dict) -> tuple[dict, dict]:
        self.d.qpos[:] = 0
        for a in ARMS:
            self.d.qpos[self.adr[a]] = q[a]
        self.mj.mj_kinematics(self.m, self.d)
        tcp = {a: self.d.site(f"tcp_{a}").xpos.copy() for a in ARMS}
        pts = {a: np.array([self.d.xpos[b] for b in self.bodies[a]]) for a in ARMS}
        return tcp, pts

    def margin(self, q: dict, skip_home: bool = True) -> tuple[float, str]:
        """The joint closest to a limit; by default not a joint resting at the home pose 0 that is its own limit (j2, j3)."""
        best, which = 9.0, ""
        for a in ARMS:
            for i, (c, (lo, hi)) in enumerate(zip(q[a], self.rng[a])):
                if skip_home and abs(c) < 0.05 and min(abs(lo), abs(hi)) < 1e-6:
                    continue
                v = min(c - lo, hi - c)
                if v < best:
                    best, which = v, f"{a}_j{i + 1}"
        return best, which


def inspect(trial: Path, last_s: float = 4.0, idle_s: float = 3.0) -> str:
    out: list[str] = []
    say = out.append
    rows = _jsonl(trial / "commands.jsonl")
    log = _jsonl(trial / "workspace" / "real" / "log.jsonl")
    link = (trial / "se3_link.log").read_text(errors="replace") if (trial / "se3_link.log").exists() else ""
    say(f"trial {trial.name}: {len(rows)} commands, {len(log)} scripts (times are this computer's local time)")
    for line in link.splitlines():
        if re.search(r"episode ended|relay status|session closed|session error|refused", line):
            say("  " + line.strip()[:400])
    if not rows:
        say("no commands.jsonl: nothing was sent"); return "\n".join(out)
    kin = Kin()
    bounds, prev, seen = [], 0, {}
    for e in log:
        end = (e.get("state") or {}).get("steps_used", prev)
        name = e.get("script", "?").split("/")[-1]
        seen[name] = seen.get(name, 0) + 1
        bounds.append((prev, end, name if seen[name] == 1 else f"{name} (run {seen[name]})", e.get("status"), e.get("error")))
        prev = end

    def script_of(step: int) -> str:
        for lo, hi, name, *_ in bounds:
            if lo < step <= hi:
                return name
        return "?"

    dec, p = [], None
    for r in rows:
        tcp, pts = kin.fk(r["cmd"])
        mg, which = kin.margin(r["cmd"])
        jump = max(abs(c - q) for a in ARMS for c, q in zip(r["cmd"][a], p["cmd"][a])) if p else 0.0
        moved = [a for a in ARMS if p and max(abs(c - q) for c, q in zip(r["cmd"][a], p["cmd"][a])) > 1e-4]
        track = max(abs(c - q) for a in ARMS for c, q in zip(r["cmd"][a], r["q"][a]))
        zlow = min(min(float(pts[a][:, 2].min()), float(tcp[a][2])) for a in ARMS)
        sep = min(float(np.linalg.norm(x - y)) for x in pts["left"] for y in pts["right"])
        dec.append(dict(r=r, tcp=tcp, mg=mg, which=which, jump=jump, moved=moved, track=track, zlow=zlow, sep=sep,
                        script=script_of(r["step"]), dt=(r["t"] - p["t"]) if p else 0.0))
        p = r
    with open(trial / "commands_decoded.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "time", "script"] + [f"{a}_cmd_j{i}" for a in ARMS for i in range(1, 7)]
                   + [f"{a}_meas_j{i}" for a in ARMS for i in range(1, 7)] + ["left_g_cmd", "right_g_cmd"]
                   + [f"{a}_tcp_{c}" for a in ARMS for c in "xyz"]
                   + ["closest_limit_rad", "closest_limit_joint", "jump_rad", "track_err_rad", "lowest_point_z", "arm_separation_m"])
        for d in dec:
            r = d["r"]
            w.writerow([r["step"], _hms(r["t"]), d["script"]] + [round(x, 4) for a in ARMS for x in r["cmd"][a]]
                       + [round(x, 4) for a in ARMS for x in r["q"][a]] + [(r.get("g_cmd") or {}).get(a) for a in ARMS]
                       + [round(float(x), 4) for a in ARMS for x in d["tcp"][a]]
                       + [round(d["mg"], 4), d["which"], round(d["jump"], 4), round(d["track"], 4), round(d["zlow"], 4), round(d["sep"], 3)])

    say("\nper script: time | commands | arm moved | moving arm tool point start -> end (m) | lowest tool point z | closest joint limit (rad)")
    for lo, hi, name, status, err in bounds:
        ds = [d for d in dec if d["script"] == name]
        if not ds:
            say(f"  {name}: no commands ({status})"); continue
        arms = sorted({a for d in ds for a in d["moved"]})
        a = arms[0] if arms else "right"
        zmin = {b: min(d["tcp"][b][2] for d in ds if b in d["moved"]) for b in arms}
        near = min((d for d in ds if d["which"].split("_")[0] in arms), key=lambda d: d["mg"], default=None)
        say(f"  {name}: {_hms(ds[0]['r']['t'])[:-3]}-{_hms(ds[-1]['r']['t'])[:-3]} | {len(ds)} | {','.join(arms) or '-'} | "
            f"{np.round(ds[0]['tcp'][a], 3).tolist()} -> {np.round(ds[-1]['tcp'][a], 3).tolist()} | "
            + ", ".join(f"{b} {v:.3f}" for b, v in zmin.items())
            + (f" | {near['which']} {near['mg']:.3f}" if near else "") + ("" if status == "finished" else f"  [{status}: {str(err)[:120]}]"))

    say("\njoint limits: commanded range vs the joint's range; closest approach (rad); commands within 0.05 rad")
    for a in ARMS:
        for i in range(6):
            c = np.array([d["r"]["cmd"][a][i] for d in dec]); lo, hi = kin.rng[a][i]
            mg = np.minimum(c - lo, hi - c); k = int(mg.argmin())
            flag = "  <-- at the limit" if mg.min() < 0.005 and abs(c[k]) > 0.05 else ("  (home pose: 0 is this joint's limit)" if mg.min() < 0.05 and abs(c[k]) < 0.05 else "")
            say(f"  {a} j{i + 1} [{lo:+.3f}, {hi:+.3f}]: commanded [{c.min():+.3f}, {c.max():+.3f}], closest {mg.min():+.4f} at "
                f"{_hms(dec[k]['r']['t'])} ({dec[k]['script']}), {(mg < 0.05).sum()} within 0.05{flag}")

    j = np.array([d["jump"] for d in dec[1:]]); gaps = np.array([d["dt"] for d in dec[1:]])
    mv = j > 1e-4
    meas = np.array([max(abs(x - y) for a in ARMS for x, y in zip(d["r"]["q"][a], q["r"]["q"][a])) for q, d in zip(dec, dec[1:])])
    if mv.any():
        say(f"\nspeed: each command asks for its jump within 0.05 s, then holds until the next command (median {np.median(gaps[mv]):.3f} s later)")
        say(f"  jump median {np.median(j[mv]):.3f} rad, p95 {np.percentile(j[mv], 95):.3f}, max {j.max():.3f} -> peak commanded joint speed {j.max() / 0.05:.2f} rad/s")
        say(f"  measured joint speed between commands: median {np.median(meas[mv] / gaps[mv]):.2f} rad/s, max {np.max(meas / np.maximum(gaps, 1e-3)):.2f} rad/s")
        kt = max(range(len(dec)), key=lambda i: dec[i]["track"])
        say(f"  tracking error (command - measured): max {dec[kt]['track']:.3f} rad at {_hms(dec[kt]['r']['t'])} ({dec[kt]['script']}); "
            f"lowest tool point / link z {min(d['zlow'] for d in dec):.3f} m; closest left-right link distance {min(d['sep'] for d in dec):.3f} m")

    say("\narms not following the commands for > 3 s (measured joints still while the commands moved on): at contact this is a "
        "press against an object; in mid-air the station was holding the arm")
    nf = [(a, *x) for a in ARMS for x in not_following(rows, a)]
    for a, i, j, g, drift in sorted(nf, key=lambda x: x[1]):
        z = float(kin.fk(rows[i]["q"])[0][a][2])   # the measured tool point
        say(f"  {a}: {_hms(rows[i]['t'])[:-3]} -> {_hms(rows[j]['t'])[:-3]} ({rows[j]['t'] - rows[i]['t']:.0f} s, {j - i + 1} commands, {dec[i]['script']}): "
            f"gap up to {g:.2f} rad, measured moved {drift:.3f} rad, tool point z {z:.3f} m{' (mid-air)' if z > 0.08 else ' (low: likely contact)'}")
    if not nf:
        say("  none")

    idle = [(q, d) for q, d in zip(dec, dec[1:]) if d["dt"] > idle_s]
    span = dec[-1]["r"]["t"] - dec[0]["r"]["t"]
    say(f"\nidle periods > {idle_s:.0f} s (no command: the agent is thinking; the arms hold their last target): "
        f"{sum(d['dt'] for _, d in idle):.0f} s of {span:.0f} s ({100 * sum(d['dt'] for _, d in idle) / max(span, 1):.0f}%)")
    for q, d in idle:
        say(f"  {_hms(q['r']['t'])[:-3]} -> {_hms(d['r']['t'])[:-3]} {d['dt']:5.1f} s   held at: "
            + "  ".join(f"{a} {np.round(q['tcp'][a], 3).tolist()}{' (raised)' if q['tcp'][a][2] > 0.1 and max(abs(x) for x in q['r']['cmd'][a]) > 0.1 else ''}" for a in ARMS))

    t_end = dec[-1]["r"]["t"]
    say(f"\nthe last {last_s:.0f} s of commands (joint closest to a limit, jump, tracking error, tool points):")
    for d in dec:
        if d["r"]["t"] >= t_end - last_s:
            say(f"  {d['r']['step']} {_hms(d['r']['t'])} {d['script']}: {d['which']} {d['mg']:+.3f} | jump {d['jump']:.3f} | track {d['track']:.3f} | "
                + "  ".join(f"{a} {np.round(d['tcp'][a], 3).tolist()}" for a in ARMS))

    obs = _jsonl(trial / "se3_obs.jsonl")
    if obs:
        say(f"\nstation observations: {len(obs)} ({len(obs) / max(obs[-1]['wall'] - obs[0]['wall'], 1):.1f}/s)")
        for a in ARMS:
            for key, unit in (("temp", "C"), ("tau", "Nm")):
                vals = np.array([[np.nan if v is None else abs(v) for v in o["arms"][a][key]] for o in obs], dtype=float)
                if np.isfinite(vals).any():
                    fin = np.isfinite(vals).any(axis=1)
                    k = int(np.nanargmax(np.where(fin[:, None], vals, -np.inf).max(axis=1))); jj = int(np.nanargmax(vals[k]))
                    per_joint = np.nanmax(vals[fin], axis=0)
                    last = vals[np.flatnonzero(fin)[-1]]
                    say(f"  {a} {'motor temperature' if key == 'temp' else '|torque|'} ({unit}): max {vals[k, jj]:.1f} (j{jj + 1}, {_hms(obs[k]['wall'])}); "
                        f"max per joint {np.round(per_joint, 1).tolist()}; last reading {np.round(last, 1).tolist()}")
                else:
                    say(f"  {a} {key}: not reported by the station")
    if obs:
        W = np.array([o["wall"] for o in obs]); T = np.array([o["t"] for o in obs])
        mins = np.arange(W[0], W[-1] + 1e-6, 60.0)
        say("  observations per second, by minute: " + " ".join(f"{_hms(m)[:5]} {((W >= m) & (W < m + 60)).sum() / 60:.1f}" for m in mins))
        for a in ARMS:
            def per_min(key: str, j: int, f) -> str:
                v = np.array([np.nan if o["arms"][a][key][j] is None else abs(o["arms"][a][key][j]) for o in obs], dtype=float)
                out = []
                for m in mins:
                    w = v[(W >= m) & (W < m + 60)]
                    out.append(f"{f(w):.0f}" if np.isfinite(w).any() else "-")
                return " ".join(out)
            say(f"  {a} shoulder (j2) by minute: temperature C [{per_min('temp', 1, np.nanmax)}]; |torque| Nm mean [{per_min('tau', 1, np.nanmean)}]")
        for k in np.flatnonzero(np.diff(W) > 3.0):
            say(f"  no observation from the station for {W[k + 1] - W[k]:.1f} s after {_hms(W[k])} (commands time out after 5 s)")
        frozen = np.r_[False, T[1:] <= np.maximum.accumulate(T)[:-1] + 1e-3]   # no newer station time than seen already
        i = 0
        while i < len(obs):
            if frozen[i]:
                j = i
                while j + 1 < len(obs) and frozen[j + 1]:
                    j += 1
                if W[j] - W[i - 1] > 2.0:
                    say(f"  the station's time stood still {_hms(W[i - 1])} -> {_hms(W[j])} ({W[j] - W[i - 1]:.0f} s, {j - i + 2} observations "
                        "repeating the same joints and time: the station paused or its arm data stalled; commands wait for it)")
                i = j + 1
            else:
                i += 1
    chunks = _jsonl(trial / "se3_chunks.jsonl")
    if chunks:
        kinds = {}
        for c in chunks:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        say(f"\nchunks sent: {kinds}; last at {_hms(chunks[-1]['wall'])} ({chunks[-1]['kind']})")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trial", type=Path)
    ap.add_argument("--last-s", type=float, default=4.0, help="show the commands of this many seconds before the end")
    a = ap.parse_args()
    text = inspect(a.trial.resolve(), a.last_s)
    (a.trial / "inspect.txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {a.trial / 'inspect.txt'} and {a.trial / 'commands_decoded.csv'}")


if __name__ == "__main__":
    main()
