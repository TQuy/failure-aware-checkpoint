"""Build the Week 14b tables: the 3 December review's points 3 and 4.

    python experiments/w14b_table.py results > results/w14b/w14b_table.md

Expects results/w14b/seedN/m900/failure-aware-{noslow,guard}-900/ and
results/w14b/seedN/m3600/dcp-86/, and the Week 13 runs in results/w13/.
Each new run is compared with the Week 13 run of the same seed and rate,
which used the same kill times on a different boot. Lost time is measured
against each boot's own reference run.

The restart-aware model is tested here on runs that played no part in
finding it: its inputs are the pooled Week 13 inputs, fixed before these
runs were made.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w13_table import POLICIES as W13_POLICIES  # noqa: E402
from w13_table import ci, find_cell, pooled_inputs, predict, redone_restart_aware, run_facts  # noqa: E402

NEW = {  # key: label, rate, cell folder
    "noslow": ("Failure-aware, no slowdown term", 900, "failure-aware-noslow-900"),
    "guard": ("Failure-aware, restore guard", 900, "failure-aware-guard-900"),
    "dcp86": ("DCP every 86 steps", 3600, "dcp-86"),
}
GUARD = 30


def new_cell(root: Path, seed: int, key: str) -> Path | None:
    _, rate, cell = NEW[key]
    d = root / "w14b" / f"seed{seed}" / f"m{rate}" / cell
    if (d / "accounting.json").exists() and "finished:" in (d / "cell.txt").read_text():
        return d
    return None


def decisions(r: dict) -> list[dict]:
    return [e for e in r["events"] if e["event"] == "interval" and e.get("costs")]


def guard_check(r: dict) -> tuple[int, int, int]:
    """Decisions within GUARD steps after a restore, how many kept the restored step estimates,
    and restores whose checkpoint was saved before any estimate existed (nothing to keep)."""
    ev = r["events"]
    within = kept = empty = 0
    for i, e in enumerate(ev):
        if e["event"] != "restore" or not e.get("found"):
            continue
        after = [x for x in ev[i + 1:] if x["event"] in ("interval", "start")]
        restored = after[0]["costs"] if after and after[0]["event"] == "interval" else None
        if restored is None:
            empty += 1
            continue
        for x in after[1:]:
            if x["event"] == "start" or x["step"] > e["step"] + GUARD:
                break
            within += 1
            kept += (x["costs"]["step"] == restored["step"] and x["costs"]["slowdown"] == restored["slowdown"])
    return within, kept, empty


def main(root: Path) -> None:
    seeds = sorted(int(p.name[4:]) for p in (root / "w14b").glob("seed*")
                   if all(new_cell(root, int(p.name[4:]), k) for k in NEW))
    w13 = {(pol, m, s): run_facts(d) for s in range(1, 6) for m in (900, 3600) for pol in W13_POLICIES
           if (d := find_cell(root, s, m, pol)) is not None}
    new = {(k, s): run_facts(new_cell(root, s, k)) for s in seeds for k in NEW}
    kind = lambda pol: "dcp" if pol.startswith("dcp") else "two-phase"  # noqa: E731
    inputs = {k: pooled_inputs([r for (pol, _, _), r in w13.items() if kind(pol) == k])
              for k in ("two-phase", "dcp")}

    print(f"Seeds with all three new runs finished: {', '.join(map(str, seeds))}.\n")

    same = all(new[k, s]["kill_times"] == w13["cf1", NEW[k][1], s]["kill_times"] for k in NEW for s in seeds)
    print(f"Kill times identical to the Week 13 run of the same seed and rate: {'yes' if same else 'NO'}.\n")

    # 1. point 3
    print("## 1. Point 3: the fixed failure-aware rule, one failure per 15 minutes\n")
    print("Lost GPU-seconds per training hour. Week 13 rows and new rows share kill times "
          "but not the boot.\n")
    print("| Policy | " + " | ".join(f"Seed {s}" for s in seeds) + " | Mean |")
    print("|---|" + "---|" * (len(seeds) + 1))
    rows = [(W13_POLICIES[p][0] + " (Week 13)", [w13[p, 900, s] for s in seeds]) for p in ("cf1", "cf5", "fa")]
    rows += [(NEW[k][0] + " (new)", [new[k, s] for s in seeds]) for k in ("noslow", "guard")]
    for label, rs in rows:
        print(f"| {label} | " + " | ".join(f"{r['lost_s_per_hour']:.0f}" for r in rs)
              + f" | {statistics.fmean(r['lost_s_per_hour'] for r in rs):.0f} |")
    print("| Kills in the run | " + " | ".join(str(new["guard", s]["kills"]) for s in seeds) + " | |")
    print()
    print("| Run | " + " | ".join(f"Seed {s}" for s in seeds) + " |")
    print("|---|" + "---|" * len(seeds))
    for label, rs in [("Clean step, Week 13 boot (s)", [w13["fa", 900, s] for s in seeds]),
                      ("Clean step, new boot (s)", [new["guard", s] for s in seeds])]:
        print(f"| {label} | " + " | ".join(f"{r['clean_step_s']:.2f}" for r in rs) + " |")
    for label, rs in [("Failure-aware (Week 13)", [w13["fa", 900, s] for s in seeds]),
                      ("No slowdown term", [new["noslow", s] for s in seeds]),
                      ("Restore guard", [new["guard", s] for s in seeds]),
                      ("CheckFreq 1% (Week 13)", [w13["cf1", 900, s] for s in seeds])]:
        print(f"| Interval chosen, {label} (steps) | " + " | ".join(
            f"{min(r['interval_steps'][3:])}–{max(r['interval_steps'][3:])}" for r in rs) + " |")
    print()

    print("Paired differences over shared kill times (first minus second, seconds per hour, "
          "mean [95% interval]). They include the boot-to-boot difference.\n")
    for a in ("noslow", "guard"):
        for b in ("cf1", "cf5", "fa"):
            d = [new[a, s]["lost_s_per_hour"] - w13[b, 900, s]["lost_s_per_hour"] for s in seeds]
            base = statistics.fmean(w13[b, 900, s]["lost_s_per_hour"] for s in seeds)
            print(f"- {NEW[a][0]} minus {W13_POLICIES[b][0]}: {ci(d)} (n = {len(d)}; "
                  f"{100 * statistics.fmean(d) / base:+.0f}% of {W13_POLICIES[b][0]})")
    print()

    print("Interval decisions after the first save, and the flaw the fixes address "
          "(an interval of 25 steps or more):\n")
    print("| Rule | Decisions | 25 steps or more | Slowdown estimate 5% or more | Mean interval (steps) |")
    print("|---|---|---|---|---|")
    for label, rs in [("Failure-aware (Week 13)", [w13["fa", 900, s] for s in seeds]),
                      ("No slowdown term", [new["noslow", s] for s in seeds]),
                      ("Restore guard", [new["guard", s] for s in seeds])]:
        ds = [e for r in rs for e in decisions(r)]
        print(f"| {label} | {len(ds)} | {sum(e['steps'] >= 25 for e in ds)} | "
              f"{sum(e['costs']['slowdown'] >= 0.05 for e in ds)} | {statistics.fmean(e['steps'] for e in ds):.1f} |")
    within = kept = empty = 0
    for s in seeds:
        w, k, e = guard_check(new["guard", s])
        within, kept, empty = within + w, kept + k, empty + e
    print(f"\nGuard check: {within} decisions fell within {GUARD} steps after a restore; "
          f"{kept} of them kept the step time and slowdown restored from the checkpoint. "
          f"{empty} restore(s) found a checkpoint saved before the first estimate, so there was nothing to keep.\n")

    # 2. point 4
    print("## 2. Point 4: DCP at 86 steps, one failure per 60 minutes\n")
    print("| Policy | " + " | ".join(f"Seed {s}" for s in seeds) + " | Mean |")
    print("|---|" + "---|" * (len(seeds) + 1))
    rows = [("DCP every 86 steps (new, main row)", [new["dcp86", s] for s in seeds]),
            ("DCP every 64 steps (Week 13, Week 12 setting)", [w13["dcp", 3600, s] for s in seeds]),
            ("Failure-aware (Week 13)", [w13["fa", 3600, s] for s in seeds]),
            ("CheckFreq 1% (Week 13)", [w13["cf1", 3600, s] for s in seeds])]
    for label, rs in rows:
        print(f"| {label} | " + " | ".join(f"{r['lost_s_per_hour']:.0f}" for r in rs)
              + f" | {statistics.fmean(r['lost_s_per_hour'] for r in rs):.0f} |")
    print("| Kills in the run | " + " | ".join(str(new["dcp86", s]["kills"]) for s in seeds) + " | |")
    print()
    print("| DCP run | Interval (s) | Waiting for the previous write (s per run) | Write (s, mean) | "
          "Saving (stall + slowdown, s) | Redone (s) |")
    print("|---|---|---|---|---|---|")
    for s in seeds:
        for label, r in [(f"Seed {s}, 64 steps", w13["dcp", 3600, s]), (f"Seed {s}, 86 steps", new["dcp86", s])]:
            print(f"| {label} | {r['interval_s']:.0f} | {r['waited_s']:.0f} | {statistics.fmean(r['writes']):.0f} | "
                  f"{r['stall_s'] + r['slowdown_s']:.0f} | {r['redone_s']:.0f} |")
    print()
    for b, lab in (("dcp", "DCP every 64 steps"), ("fa", "Failure-aware")):
        d = [new["dcp86", s]["lost_s_per_hour"] - w13[b, 3600, s]["lost_s_per_hour"] for s in seeds]
        print(f"- DCP every 86 steps minus {lab}: {ci(d)} (n = {len(d)})")
    print()

    # 3. restart-aware model on new runs
    print("## 3. Redone work: plain and restart-aware model on the new runs\n")
    print("Inputs are the pooled Week 13 inputs (two-phase write "
          f"{inputs['two-phase']['write']:.0f} s, DCP write {inputs['dcp']['write']:.0f} s), "
          "fixed before these runs. Each run's own measured interval and kills. Seconds, summed over seeds.\n")
    print("| Run | Kills | Measured | Plain model | Restart-aware model |")
    print("|---|---|---|---|---|")
    tot = {"m": 0.0, "p": 0.0, "a": 0.0}
    for k in NEW:
        rs = [new[k, s] for s in seeds]
        p = inputs[kind(k)]
        meas = sum(r["redone_s"] for r in rs)
        plain = sum(predict(r, p, NEW[k][1])["redone"] for r in rs)
        aware = sum(redone_restart_aware(r, p) for r in rs)
        kills = sum(r["kills"] for r in rs)
        if meas:
            print(f"| {NEW[k][0]} | {kills} | {meas:.0f} | {plain:.0f} ({100 * (plain / meas - 1):+.0f}%) | "
                  f"{aware:.0f} ({100 * (aware / meas - 1):+.0f}%) |")
            if kind(k) == "two-phase":
                tot["m"], tot["p"], tot["a"] = tot["m"] + meas, tot["p"] + plain, tot["a"] + aware
        else:
            print(f"| {NEW[k][0]} | {kills} | 0 | 0 | 0 |")
    print(f"| Two-phase runs together | | {tot['m']:.0f} | {tot['p']:.0f} ({100 * (tot['p'] / tot['m'] - 1):+.0f}%) | "
          f"{tot['a']:.0f} ({100 * (tot['a'] / tot['m'] - 1):+.0f}%) |")
    print()

    # 4. checks
    allnew = list(new.values())
    redone = bad = 0
    for r in allnew:
        first: dict[int, float] = {}
        for e in r["events"]:
            if e["event"] != "loss":
                continue
            if e["step"] in first:
                redone += 1
                bad += abs(e["loss"] - first[e["step"]]) > 1e-3
            else:
                first[e["step"]] = e["loss"]
    print("## Checks\n")
    print(f"- Accounting residual: largest {max(abs(r['residual_s']) for r in allnew):.1f} s.")
    print(f"- Kills before the first step: {sum(r['early_kills'] for r in allnew)}.")
    print(f"- Redone steps that reproduced their logged loss: {redone - bad} of {redone}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
