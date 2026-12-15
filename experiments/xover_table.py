"""Crossover test table: one backend, two write times, fixed intervals.

    python experiments/xover_table.py results/xover > results/xover/xover_table.md

GPT-2 small on one V100 per stream, one failure per 300 s on average. Cells:
f9, f36, f108 (native write) and s36, s108 (native write plus 20 s injected
before the checkpoint becomes usable). The predictions and the decision rule
below were written down before the runs (Week15_Crossover_Run_Plan.md).

1. Lost time per cell against the predictions.
2. The pre-registered paired differences over seeds with a two-sided 95% t
   interval, and the verdict of the decision rule.
3. The model per run, part by part, with the pilot inputs and each run's own
   interval and failure times.
4. Post hoc: the model with the inputs measured in these runs.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w13_table import run_facts  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
MTBF = 300.0
PILOT = {"stall": 0.127, "write": 4.7, "restore": 12.4, "delay": 20.0}
CELLS = {  # name: (label, nominal interval s, slow write?)
    "f9": ("Fast write, 9 s", 9, False),
    "f36": ("Fast write, 36 s", 36, False),
    "f108": ("Fast write, 108 s", 108, False),
    "s36": ("Slow write, 36 s", 36, True),
    "s108": ("Slow write, 108 s", 108, True),
}
PRED = {  # s/h, fixed before the runs: (Eq. 1, exact form)
    "f9": (310, 297), "f36": (434, 411), "f108": (857, 778), "s36": (674, 616), "s108": (1097, 960),
}
DIFFS = [  # (a, b, label, part of the decision rule)
    ("s36", "f36", "Slow minus fast write, 36 s", "write"),
    ("s108", "f108", "Slow minus fast write, 108 s", "write"),
    ("f108", "f9", "108 s minus 9 s, fast write", "interval"),
    ("s108", "s36", "108 s minus 36 s, slow write", "interval"),
    ("f36", "f9", "36 s minus 9 s, fast write", "reported only"),
]


def eq1(T: float, s: float, tau: float, R: float) -> float:
    return 3600 * (s / T + (tau + T / 2 + R) / MTBF)


def exact(T: float, s: float, tau: float, R: float) -> float:
    lam = 1 / MTBF
    return 3600 * (1 - (T - s) * math.exp(-lam * (R + tau + T)) / (MTBF * (1 - math.exp(-lam * T))))


def interval(xs: list[float]) -> tuple[float, float, float]:
    m = statistics.fmean(xs)
    h = T95[len(xs) - 1] * statistics.stdev(xs) / len(xs) ** 0.5
    return m, m - h, m + h


def main(root: Path) -> None:
    runs: dict[int, dict[str, dict]] = {}
    for sd in sorted(root.glob("seed*")):
        for c in CELLS:
            if (sd / c / "accounting.json").exists():
                runs.setdefault(int(sd.name[4:]), {})[c] = run_facts(sd / c)
    seeds = sorted(s for s, cs in runs.items() if len(cs) == len(CELLS))
    kills = [runs[s]["f9"]["kills"] for s in seeds]

    print("# Crossover test: GPT-2 small, one V100, one failure per 300 s\n")
    print(f"Seeds with all five cells: {seeds}; failures per run: {kills} "
          f"(total {sum(kills)}, expected {sum(runs[s]['f9']['wall_s'] for s in seeds) / MTBF:.1f}). "
          "Lost time in seconds per training hour; lower is better.\n")

    print("## 1. Lost time per cell\n")
    print("| Cell | Interval (s) | Write (s) | Stall (s) | Restart per failure (s) | Lost s/h, mean | Eq. 1, before the runs | Exact form, before the runs |")
    print("|---|---|---|---|---|---|---|---|")
    meas = {}
    for c, (name, _, _) in CELLS.items():
        rs = [runs[s][c] for s in seeds]
        meas[c] = {
            "T": statistics.fmean(r["interval_s"] for r in rs),
            "tau": statistics.fmean(w for r in rs for w in r["writes"]),
            "stall": statistics.median(x for r in rs for x in r["stalls"]),
            "R": sum(r["restart_s"] for r in rs) / max(sum(r["kills"] for r in rs), 1),
            "slow": statistics.fmean(r["slowdown_frac"] for r in rs),
            "lost": statistics.fmean(r["lost_s_per_hour"] for r in rs),
        }
        m = meas[c]
        print(f"| {name} | {m['T']:.1f} | {m['tau']:.1f} | {m['stall']:.3f} | {m['R']:.1f} "
              f"| {m['lost']:.0f} | {PRED[c][0]} | {PRED[c][1]} |")

    print("\n## 2. Paired differences over seeds against the predictions\n")
    print("| Difference | Measured, mean [95% t interval] | Exact form | Eq. 1 | Mean / exact form | Verdict |")
    print("|---|---|---|---|---|---|")
    verdicts: dict[str, list[bool]] = {"write": [], "interval": []}
    for a, b, label, part in DIFFS:
        d = [runs[s][a]["lost_s_per_hour"] - runs[s][b]["lost_s_per_hour"] for s in seeds]
        m, lo, hi = interval(d)
        pe, p1 = PRED[a][1] - PRED[b][1], PRED[a][0] - PRED[b][0]
        above = lo > 0
        near = any(lo <= p <= hi or abs(m / p - 1) <= 0.30 for p in (pe, p1))
        if part in verdicts:
            verdicts[part].append(above and near)
            v = "confirmed" if above and near else ("above 0, size missed" if above else "not separable from 0")
        else:
            v = "above 0" if above else "not separable from 0"
        print(f"| {label} | {m:+.0f} [{lo:+.0f}, {hi:+.0f}] | {pe:+d} | {p1:+d} | {m / pe:.2f} | {v} |")
    print()
    for part, name in (("write", "Write-time effect"), ("interval", "Interval effect")):
        ok = verdicts[part]
        print(f"- {name}: {'confirmed' if all(ok) else 'a miss'} by the rule fixed before the runs "
              f"({sum(ok)} of {len(ok)} differences pass).")

    print("\n## 3. The model per run, pilot inputs, each run's own interval and failure times\n")
    print("Seconds, summed over the seeds. Redone work uses the restart-aware cap.\n")
    print("| Cell | Failures | Saving: model / measured (stall + slowdown) | Redone: model / measured "
          "| Restart: model / measured | Total: model / measured | Miss |")
    print("|---|---|---|---|---|---|---|")
    for c, (name, _, slow) in CELLS.items():
        rs = [runs[s][c] for s in seeds]
        tau = PILOT["write"] + (PILOT["delay"] if slow else 0)
        save = sum(r["wall_s"] / r["interval_s"] * PILOT["stall"] for r in rs)
        redone = sum(min(u, tau + r["interval_s"] / 2) for r in rs for u in r["since_resume"])
        restart = sum(r["kills"] * PILOT["restore"] for r in rs)
        M = {k: sum(r[k] for r in rs) for k in ("stall_s", "slowdown_s", "redone_s", "restart_s", "lost_s")}
        tot = save + redone + restart
        print(f"| {name} | {sum(r['kills'] for r in rs)} | {save:.0f} / {M['stall_s'] + M['slowdown_s']:.0f} "
              f"({M['stall_s']:.0f} + {M['slowdown_s']:.0f}) | {redone:.0f} / {M['redone_s']:.0f} "
              f"| {restart:.0f} / {M['restart_s']:.0f} | {tot:.0f} / {M['lost_s']:.0f} | {100 * (tot / M['lost_s'] - 1):+.0f}% |")

    print("\n## 4. Post hoc: the model with the inputs measured in these runs\n")
    print("Not a forecast. Stall, write and restart are those of section 1. The second pair of columns adds the "
          "slowdown of steps while a write is active to the cost per save (stall + slowdown x write), which the "
          "paper's cost per save leaves out.\n")
    print("| Cell | Slowdown while writing | Eq. 1 / exact, cost = stall | Eq. 1 / exact, cost = stall + slowdown | Measured |")
    print("|---|---|---|---|---|")
    for c, (name, _, _) in CELLS.items():
        m = meas[c]
        c2 = m["stall"] + m["slow"] * min(m["tau"], m["T"])
        print(f"| {name} | {100 * m['slow']:+.0f}% | {eq1(m['T'], m['stall'], m['tau'], m['R']):.0f} / "
              f"{exact(m['T'], m['stall'], m['tau'], m['R']):.0f} | {eq1(m['T'], c2, m['tau'], m['R']):.0f} / "
              f"{exact(m['T'], c2, m['tau'], m['R']):.0f} | {m['lost']:.0f} |")

    print("\n## 5. Numbers quoted in the paper\n")
    red_m = red_p = 0.0
    parts = []
    for c, (name, _, slow) in CELLS.items():
        rs = [runs[s][c] for s in seeds]
        tau = PILOT["write"] + (PILOT["delay"] if slow else 0)
        pr = sum(min(u, tau + r["interval_s"] / 2) for r in rs for u in r["since_resume"])
        ms = sum(r["redone_s"] for r in rs)
        red_p, red_m = red_p + pr, red_m + ms
        parts.append(f"{c} {100 * (pr / ms - 1):+.0f}%")
    print(f"- Redone work, restart-aware model with pilot inputs against measured, per cell: {', '.join(parts)}; "
          f"all cells together {red_p:.0f} / {red_m:.0f} s ({100 * (red_p / red_m - 1):+.0f}%).")
    fast = [runs[s][c] for s in seeds for c in ("f9", "f36", "f108")]
    clean = statistics.fmean(e["seconds"] for r in fast for e in r["events"] if e["event"] == "step_time" and not e["writing"])
    busy = statistics.fmean(e["seconds"] for r in fast for e in r["events"] if e["event"] == "step_time" and e["writing"])
    delta = busy / clean - 1
    tau = statistics.fmean(w for r in fast for w in r["writes"])
    cost = meas["f9"]["stall"] + delta * tau
    print(f"- Fast-write runs, all steps pooled: {1000 * clean:.1f} ms per step with no write active, {1000 * busy:.1f} ms "
          f"while a write is active ({100 * delta:+.1f}%). Cost per save with the slowdown: {meas['f9']['stall']:.3f} + "
          f"{delta:.3f} x {tau:.1f} = {cost:.2f} s; Young's interval is then {math.sqrt(2 * cost * MTBF):.1f} s "
          f"(with the stall alone: {math.sqrt(2 * meas['f9']['stall'] * MTBF):.1f} s).")
    for c in CELLS:
        m = meas[c]
        c2 = m["stall"] + m["slow"] * min(m["tau"], m["T"])
        print(f"- {c}: predicted before the runs (exact form) {100 * (PRED[c][1] / m['lost'] - 1):+.0f}% from measured; "
              f"post hoc exact form with slowdown {100 * (exact(m['T'], c2, m['tau'], m['R']) / m['lost'] - 1):+.0f}%.")

    print("\nPer run (lost s/h): " + "; ".join(
        f"seed {s} ({runs[s]['f9']['kills']} failures): " + ", ".join(f"{c} {runs[s][c]['lost_s_per_hour']:.0f}" for c in CELLS)
        for s in seeds))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/xover"))
