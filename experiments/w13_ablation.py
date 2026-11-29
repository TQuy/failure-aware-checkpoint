"""Offline ablation on the Week 13 records: the cost model without the slowdown term.

    python experiments/w13_ablation.py results > results/w13/w13_ablation.md

Three questions, answered from the 27 November runs without new GPU time:

1. Interval choice. Every failure-aware decision logged the measured costs it
   used. Recompute each decision with the slowdown set to zero and count how
   many change, and by how much.
2. Prediction. Predict each run's saving cost with C = stall (no slowdown
   term) and with C = stall + slowdown x write, against the measured saving
   cost (stall plus slowdown, waiting excluded).
3. Rare failures. With the pooled Week 13 costs, the interval each rule picks
   at one failure per 6 and per 24 hours, and the model's predicted gain of
   the failure-aware rule over CheckFreq, with and without the slowdown term.
   These are the intervals the kill-free runs of 4 December would measure.
"""

from __future__ import annotations

import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from facp.cost_model import SaveCosts, checkfreq_steps, failure_aware_steps, lost_seconds_per_hour  # noqa: E402

RATES = (900, 3600)
CELLS = {"cf1": "checkfreq-0-01", "cf5": "checkfreq-0-05", "fa": "failure-aware-{m}"}


def runs(root: Path):
    for s in sorted(int(p.name[4:]) for p in (root / "w13").glob("seed*")):
        for m in RATES:
            for key, cell in CELLS.items():
                d = root / "w13" / f"seed{s}" / f"m{m}" / cell.format(m=m)
                if (d / "accounting.json").exists() and "finished:" in (d / "cell.txt").read_text():
                    yield s, m, key, d


def events(d: Path) -> list[dict]:
    return [json.loads(line) for line in open(d / "train.jsonl")]


def main(root: Path) -> None:
    all_runs = list(runs(root))

    # 1. interval decisions with and without the slowdown term
    changed = total = 0
    steps_with, steps_without, big = [], [], []
    for s, m, key, d in all_runs:
        if key != "fa":
            continue
        for e in events(d):
            if e["event"] != "interval" or not e.get("costs"):
                continue
            c = SaveCosts(**e["costs"])
            without = failure_aware_steps(replace(c, slowdown=0.0), 1.0 / m)
            total += 1
            changed += without != e["steps"]
            steps_with.append(e["steps"])
            steps_without.append(without)
            if e["steps"] - without >= 5:
                big.append((s, m, e["step"], e["steps"], without, c.slowdown))
    print("## 1. Failure-aware interval decisions without the slowdown term\n")
    print(f"- Decisions recomputed: {total}; changed: {changed} ({100 * changed / total:.0f}%).")
    print(f"- Mean interval: {statistics.fmean(steps_with):.1f} steps as run, "
          f"{statistics.fmean(steps_without):.1f} without the slowdown term.")
    print(f"- Longest interval: {max(steps_with)} as run, {max(steps_without)} without.")
    print(f"- Decisions at least 5 steps longer because of the slowdown term: {len(big)}; "
          f"their slowdown estimates: {min(b[5] for b in big):.1%} to {max(b[5] for b in big):.1%}."
          if big else "- No decision moved by 5 steps or more.")
    print()

    # 2. saving-cost prediction with and without the slowdown term
    print("## 2. Saving cost: model with and without the slowdown term (seconds, summed over seeds)\n")
    print("Measured saving = stall + slowdown, minus waiting for the previous write. "
          "Inputs pooled over all two-phase runs.\n")
    stalls, slows, writes = [], [], []
    for _, _, _, d in all_runs:
        ev = events(d)
        lives, cur = [], []
        for e in ev:
            if e["event"] == "start" and cur:
                lives.append(cur)
                cur = []
            cur.append(e)
        lives.append(cur)
        for life in lives:
            st = [e for e in life if e["event"] == "stall_end"]
            stalls += [e["stall"] - e["waited"] for e in st[1:]]
        writes += [e["write"] for e in ev if e["event"] == "write_end"]
        t = [e for e in ev if e["event"] == "step_time"]
        clean = statistics.fmean(e["seconds"] for e in t if not e["writing"])
        wr = [e["seconds"] for e in t if e["writing"]]
        slows.append(statistics.fmean(wr) / clean - 1 if wr else 0.0)
    stall, tau, slow = statistics.median(stalls), statistics.fmean(writes), statistics.fmean(slows)
    print(f"Pooled: stall {stall:.2f} s, write {tau:.0f} s, slowdown {slow:.1%}; "
          f"C = {stall:.2f} s without the term, {stall + slow * tau:.2f} s with it.\n")
    print("| Rate | Policy | Model, no slowdown term | Model, with it | Measured | Slowdown part of measured |")
    print("|---|---|---|---|---|---|")
    label = {"cf1": "CheckFreq 1%", "cf5": "CheckFreq 5%", "fa": "Failure-aware"}
    for m in RATES:
        for key in CELLS:
            rs = [d for _, mm, k, d in all_runs if mm == m and k == key]
            p0 = p1 = meas = slowpart = 0.0
            for d in rs:
                acc = json.loads((d / "accounting.json").read_text())
                ev = events(d)
                st = [e for e in ev if e["event"] == "stall_end"]
                lives_gaps = []
                prev = None
                for e in ev:
                    if e["event"] == "start":
                        prev = None
                    if e["event"] == "stall_end":
                        if prev is not None:
                            lives_gaps.append(e["t"] - prev)
                        prev = e["t"]
                T = statistics.fmean(lives_gaps)
                W = acc["wall_s"]
                p0 += W * stall / T
                p1 += W * (stall + slow * tau) / T
                waited = sum(e["waited"] for e in st)
                meas += acc["stall_s"] + acc["slowdown_s"] - waited
                slowpart += acc["slowdown_s"]
            print(f"| {m // 60} min | {label[key]} | {p0:.0f} ({100 * (p0 / meas - 1):+.0f}%) | "
                  f"{p1:.0f} ({100 * (p1 / meas - 1):+.0f}%) | {meas:.0f} | {slowpart:.0f} |")
    print()

    # 3. rare failures: intervals and predicted gains
    step = statistics.fmean(json.loads((d / "accounting.json").read_text())["clean_step_s"] for *_, d in all_runs)
    restore = 90.0
    print("## 3. Rare failures: intervals and predicted gain (pooled Week 13 costs)\n")
    print(f"Step {step:.2f} s, restart {restore:.0f} s per kill. CheckFreq ignores the failure rate, "
          "so its interval is the same at every rate.\n")
    print("| Failure every | Slowdown term | CheckFreq 1% / 5% (steps) | Failure-aware (steps) | "
          "Lost s/h, CheckFreq 1% | Lost s/h, failure-aware | Predicted gain |")
    print("|---|---|---|---|---|---|---|")
    for hours in (0.25, 1, 6, 24):
        lam = 1.0 / (hours * 3600)
        for with_slow in (True, False):
            c = SaveCosts(step=step, stall=stall, write=tau, slowdown=slow if with_slow else 0.0, restore=restore)
            k1, k5, kf = checkfreq_steps(c, 0.01), checkfreq_steps(c, 0.05), failure_aware_steps(c, lam)
            l1 = lost_seconds_per_hour(k1 * step, c, lam)
            lf = lost_seconds_per_hour(kf * step, c, lam)
            print(f"| {hours:g} h | {'yes' if with_slow else 'no'} | {k1} / {k5} | {kf} | {l1:.0f} | {lf:.0f} | "
                  f"{100 * (l1 - lf) / l1:.1f}% |")
    print()
    print("The gain at 6 and 24 hours comes from the saving term: the failure-aware rule saves less often. "
          "A kill-free run at each interval measures that saving cost directly; the redone-work term was "
          "checked by the kills at 15 and 60 minutes.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
