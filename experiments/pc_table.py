"""Positive-control table: GPT-2 small on one local GPU, one failure per 3 minutes.

    python experiments/pc_table.py results/pc > results/pc/pc_table.md

1. Lost time per policy and the paired differences CheckFreq - failure-aware over
   seeds, with a two-sided 95% t interval, against the differences the model
   predicted before the runs (Week15_Positive_Control_Run_Plan.md).
2. The model per run, part by part, with the pilot inputs fixed before the runs
   (stall 0.355 s, write 2.30 s, restart 9.8 s per kill) and each run's own
   interval and kill times: the same check as the paper's Table 1.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w13_table import T95, run_facts  # noqa: E402

PILOT = {"stall": 0.355, "write": 2.30, "restore": 9.8}
MTBF = 180.0
PREDICTED = {"fa": 468, "cf1": 633, "cf5": 493}          # s/h, fixed before the runs
NAMES = {"fa": "Failure-aware", "cf1": "CheckFreq 1%", "cf5": "CheckFreq 5%"}


def ci(xs: list[float]) -> str:
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return f"{m:+.0f} (n = 1)"
    h = T95[len(xs) - 1] * statistics.stdev(xs) / len(xs) ** 0.5
    verdict = "" if m - h > 0 or m + h < 0 else ", not separable"
    return f"{m:+.0f} [{m - h:+.0f}, {m + h:+.0f}] (n = {len(xs)}{verdict})"


def predict(r: dict) -> dict:
    T, W, k = r["interval_s"], r["wall_s"], r["kills"]
    cap = PILOT["write"] + T / 2
    return {"save": W / T * PILOT["stall"],
            "redone_plain": k * cap,
            "redone": sum(min(u, cap) for u in r["since_resume"]),
            "restart": k * PILOT["restore"]}


def main(root: Path) -> None:
    runs: dict[int, dict[str, dict]] = {}
    for sd in sorted(root.glob("seed*")):
        seed = int(sd.name[4:])
        for p in NAMES:
            if (sd / p / "accounting.json").exists():
                runs.setdefault(seed, {})[p] = run_facts(sd / p)
    complete = sorted(s for s, ps in runs.items() if len(ps) == 3)

    print("# Positive control: GPT-2 small, one local GPU, one failure per 3 minutes\n")
    print(f"Seeds with all three policies: {complete}. Lost time in seconds per hour; lower is better.\n")
    print("## 1. Lost time and paired differences\n")
    print("| Policy | Mean interval (s) | Kills per run | Lost s/h, mean | Predicted before the runs |")
    print("|---|---|---|---|---|")
    for p, name in NAMES.items():
        rs = [runs[s][p] for s in complete]
        if not rs:
            continue
        print(f"| {name} | {statistics.fmean(r['interval_s'] for r in rs):.1f} "
              f"| {statistics.fmean(r['kills'] for r in rs):.1f} "
              f"| {statistics.fmean(r['lost_s_per_hour'] for r in rs):.0f} | {PREDICTED[p]} |")
    print("\n| Paired difference (positive = failure-aware lost less) | Measured, mean [95% t interval] | Predicted |")
    print("|---|---|---|")
    for b in ("cf1", "cf5"):
        d = [runs[s][b]["lost_s_per_hour"] - runs[s]["fa"]["lost_s_per_hour"] for s in complete]
        rel = [x / runs[s][b]["lost_s_per_hour"] * 100 for x, s in zip(d, complete)]
        base = statistics.fmean(runs[s][b]["lost_s_per_hour"] for s in complete)
        if d:
            # Ratio of means, the same definition as the predicted percentage; the mean of the
            # per-seed percentages is given in brackets.
            print(f"| {NAMES[b]} - failure-aware | {ci(d)} s/h; {100 * statistics.fmean(d) / base:+.0f}% of "
                  f"{NAMES[b]}'s mean loss (mean of per-seed percentages {statistics.fmean(rel):+.0f}%) "
                  f"| {PREDICTED[b] - PREDICTED['fa']:+d} s/h ({100 * (PREDICTED[b] - PREDICTED['fa']) / PREDICTED[b]:+.0f}%) |")

    print("\n## 2. The model per part, pilot inputs fixed before the runs\n")
    print("Seconds, summed over the complete seeds. Each run gives the model its own interval and kill times.\n")
    print("| Policy | Kills | Saving: model / measured | Redone: restart-aware / plain / measured "
          "| Restart: model / measured | Total: model / measured | Miss |")
    print("|---|---|---|---|---|---|---|")
    for p, name in NAMES.items():
        rs = [runs[s][p] for s in complete]
        if not rs:
            continue
        pr = [predict(r) for r in rs]
        P = {k: sum(x[k] for x in pr) for k in pr[0]}
        M = {"save": sum(r["stall_s"] + r["slowdown_s"] for r in rs), "redone": sum(r["redone_s"] for r in rs),
             "restart": sum(r["restart_s"] for r in rs), "lost": sum(r["lost_s"] for r in rs)}
        tot = P["save"] + P["redone"] + P["restart"]
        print(f"| {name} | {sum(r['kills'] for r in rs)} | {P['save']:.0f} / {M['save']:.0f} "
              f"| {P['redone']:.0f} / {P['redone_plain']:.0f} / {M['redone']:.0f} "
              f"| {P['restart']:.0f} / {M['restart']:.0f} | {tot:.0f} / {M['lost']:.0f} "
              f"| {100 * (tot / M['lost'] - 1):+.0f}% |")
    print("\nRedone miss per policy (restart-aware): " + "; ".join(
        f"{NAMES[p]} {100 * (sum(predict(runs[s][p])['redone'] for s in complete) / max(sum(runs[s][p]['redone_s'] for s in complete), 1e-9) - 1):+.0f}%"
        for p in NAMES if complete))
    print("\n## 3. Post hoc: the model with the inputs measured in these runs\n")
    print("Not a forecast: the inputs below were measured in the runs themselves. Stall is the median, write the mean, "
          "restart the mean per kill, pooled over each policy's runs; the interval is the one each policy used. "
          "L(T) = 3600 (s/T + (tau + T/2 + R)/M), M = 180 s.\n")
    print("| Policy | Stall (s) | Write (s) | Restart per kill (s) | Interval (s) | Model s/h | Measured s/h | Miss |")
    print("|---|---|---|---|---|---|---|---|")
    model_ph = {}
    for p, name in NAMES.items():
        rs = [runs[s][p] for s in complete]
        if not rs:
            continue
        stall = statistics.median(x for r in rs for x in r["stalls"])
        tau = statistics.fmean(x for r in rs for x in r["writes"])
        R = sum(r["restart_s"] for r in rs) / max(sum(r["kills"] for r in rs), 1)
        T = statistics.fmean(r["interval_s"] for r in rs)
        L = 3600 * (stall / T + (tau + T / 2 + R) / MTBF)
        meas = statistics.fmean(r["lost_s_per_hour"] for r in rs)
        model_ph[p] = L
        print(f"| {name} | {stall:.3f} | {tau:.2f} | {R:.1f} | {T:.1f} | {L:.0f} | {meas:.0f} | {100 * (L / meas - 1):+.0f}% |")
    if {"fa", "cf1"} <= model_ph.keys():
        d = [runs[s]["cf1"]["lost_s_per_hour"] - runs[s]["fa"]["lost_s_per_hour"] for s in complete]
        print(f"\nCheckFreq 1% - failure-aware: model with measured inputs {model_ph['cf1'] - model_ph['fa']:+.0f} s/h, "
              f"measured {statistics.fmean(d):+.0f} s/h.")
        if len(d) > 1:
            sd = statistics.stdev(d)
            need = ((1.96 + 0.84) * sd / statistics.fmean(d)) ** 2
            print(f"Spread of the per-seed difference: sd {sd:.0f} s/h; separating a difference of this size at 80% power "
                  f"needs about {need:.0f} seeds (normal approximation).")
    print("\nPer run (lost s/h): " + "; ".join(
        f"seed {s}: " + ", ".join(f"{p} {runs[s][p]['lost_s_per_hour']:.0f}" for p in NAMES if p in runs[s])
        for s in sorted(runs)))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/pc"))
