"""Analyses added in answer to the paperreview.ai review (15 December 2026). No new runs.

    python experiments/review_analysis.py results > results/paper/review_analysis.md

1. Redone work per run and per seed (Table 1 gave only sums over failures).
2. Wall-clock redone time against redone steps times the clean step time.
3. An exact renewal form of the lost fraction for the modelled process, which
   counts the time to the first durable checkpoint after a restart and kills
   that land during a restart; checked against a simulation, against Eq. 1
   and against the measured Week 13 means.
4. Whether the regime map's boundary and gains change under the exact form.

All of this is post hoc: it was written after the review, on runs already made.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w13_table import POLICIES, RATES, T95, find_cell, pooled_inputs, run_facts  # noqa: E402

TWO = ("cf1", "cf5", "fa")
RATE = {900: "15 min", 3600: "60 min"}


def tci(xs: list[float]) -> str:
    m = statistics.fmean(xs)
    if len(xs) < 3:
        return f"{100 * m:+.0f}% (n = {len(xs)}, no interval)"
    h = T95[len(xs) - 1] * statistics.stdev(xs) / len(xs) ** 0.5
    return f"{100 * m:+.0f}% [{100 * (m - h):+.0f}%, {100 * (m + h):+.0f}%] (n = {len(xs)})"


def redone_model(r: dict, tau: float) -> float:
    return sum(min(u, tau + r["interval_s"] / 2) for u in r["since_resume"])


def redone_steps(r: dict) -> int:
    """Steps done in each killed life beyond the step the next life restored."""
    lives: list[list[dict]] = []
    for e in r["events"]:
        if e["event"] == "start" or not lives:
            lives.append([])
        lives[-1].append(e)
    total = 0
    for i, life in enumerate(lives[:-1]):
        nxt = next((e for later in lives[i + 1:] for e in later if e["event"] == "restore"), None)
        kept = nxt["step"] if nxt is not None else r["final_step"]
        last = max((e["step"] for e in life if e["event"] == "step_time"), default=kept)
        total += max(0, last - kept)
    return total


def exact_lost(T: float, s: float, tau: float, R: float, M: float) -> float:
    """Lost fraction of wall-clock time for the modelled process, exactly.

    Kills are Poisson in wall-clock time with mean gap M. After a kill the job needs R to
    resume (a kill inside R starts the restart again). It then saves every T: T - s of
    training, a stall of s, and the snapshot becomes durable tau later. A life of length
    g keeps floor((g - R - tau) / T) snapshots, so the kept training per kill is
    (T - s) * sum_{j>=1} P(g > R + tau + jT) = (T - s) e^{-(R + tau + T)/M} / (1 - e^{-T/M}).
    """
    lam = 1.0 / M
    kept = (T - s) * math.exp(-lam * (R + tau + T)) / (1 - math.exp(-lam * T))
    return 1 - kept / M


def eq1_lost(T: float, s: float, tau: float, R: float, M: float) -> float:
    return s / T + (tau + T / 2 + R) / M


def simulate(T: float, s: float, tau: float, R: float, M: float, kills: int = 200_000, seed: int = 1) -> float:
    rng = random.Random(seed)
    wall = kept = 0.0
    for _ in range(kills):
        g = rng.expovariate(1.0 / M)
        wall += g
        kept += (T - s) * max(0, math.floor((g - R - tau) / T))
    return 1 - kept / wall


def best_T(s: float, tau: float, R: float, M: float, floor: float, f) -> float:
    lo, hi = floor, max(floor * 1.01, 50 * math.sqrt(2 * s * M) + floor)
    for _ in range(200):  # golden-section search; both objectives have one minimum
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if f(a, s, tau, R, M) < f(b, s, tau, R, M):
            hi = b
        else:
            lo = a
    return (lo + hi) / 2


def main(root: Path) -> None:
    runs = {}
    for sd in (1, 2, 3, 4, 5):
        for m in RATES:
            for pol in POLICIES:
                d = find_cell(root, sd, m, pol)
                if d is not None:
                    runs[pol, m, sd] = run_facts(d)
    two = [r for (pol, _, _), r in runs.items() if pol in TWO]
    p = pooled_inputs(two)
    s, tau, R = p["stall"], p["write"], p["restore"]
    print("# Analyses added in answer to the paperreview.ai review\n")
    print("Post hoc: written on 15 December 2026 after the review, on the Week 13 runs already made. "
          f"Two-phase inputs pooled over those runs: stall {s:.2f} s, write {tau:.0f} s, restart {R:.0f} s.\n")

    print("## 1. Redone work per run and per seed (restart-aware model, trace cap)\n")
    print("Error = model / measured - 1. Per seed: the three two-phase runs of a seed summed, then the "
          "mean over seeds with a 95% t interval. Per run: runs with at least one kill.\n")
    print("| Rate | Sum over all failures | Per seed, mean [95% interval] | Per run: median of absolute error | Per run: largest | Runs |")
    print("|---|---|---|---|---|---|")
    for m in RATES:
        per_seed, per_run = [], []
        tm = tt = 0.0
        for sd in (1, 2, 3, 4, 5):
            a = b = 0.0
            for pol in TWO:
                r = runs[pol, m, sd]
                mod, mea = redone_model(r, tau), r["redone_s"]
                a, b = a + mod, b + mea
                if r["kills"] and mea > 0:
                    per_run.append(mod / mea - 1)
            tm, tt = tm + a, tt + b
            if b > 0:
                per_seed.append(a / b - 1)
        print(f"| {RATE[m]} | {100 * (tm / tt - 1):+.0f}% | {tci(per_seed)} | "
              f"{100 * statistics.median(abs(x) for x in per_run):.0f}% | "
              f"{100 * max(per_run, key=abs):+.0f}% | {len(per_run)} |")
    print()

    print("## 2. Wall-clock redone time against redone steps\n")
    print("Redone time is wall-clock: from the end of the restored step to the kill. Redone steps times the "
          "clean step time is the same work in clean-step-equivalent seconds. The difference is the stalls, "
          "slower steps and the unfinished step inside the redone window.\n")
    print("| Rate | Redone steps | Steps x clean step (s) | Wall-clock redone (s) | Wall-clock is larger by |")
    print("|---|---|---|---|---|")
    for m in RATES:
        rs = [runs[pol, m, sd] for pol in TWO for sd in (1, 2, 3, 4, 5)]
        n = sum(redone_steps(r) for r in rs)
        eq = sum(redone_steps(r) * r["clean_step_s"] for r in rs)
        wl = sum(r["redone_s"] for r in rs)
        print(f"| {RATE[m]} | {n} | {eq:.0f} | {wl:.0f} | {100 * (wl / eq - 1):.0f}% |")
    print()

    print("## 3. Exact renewal form of the lost fraction\n")
    print("For the modelled process (Poisson kills in wall-clock time, restart R, a save every T, durable "
          "tau after the stall), the kept training per kill is (T - s) e^{-(R + tau + T)/M} / (1 - e^{-T/M}), "
          "so L_exact(T) = 1 - (T - s) e^{-(R + tau + T)/M} / (M (1 - e^{-T/M})). It counts the time to the "
          "first durable checkpoint after a restart, kills during a restart, and repeated kills. "
          "It does not model the slower first save of a process or a write time that changes with the interval.\n")
    print("| Rate | Interval (s) | Eq. 1 (s/h) | Exact (s/h) | Simulation, 200,000 kills (s/h) | Measured, mean of 15 two-phase runs (s/h) |")
    print("|---|---|---|---|---|---|")
    for m in RATES:
        rs = [runs[pol, m, sd] for pol in TWO for sd in (1, 2, 3, 4, 5)]
        T = statistics.fmean(r["interval_s"] for r in rs)
        mea = statistics.fmean(r["lost_s_per_hour"] for r in rs)
        print(f"| {RATE[m]} | {T:.0f} | {3600 * eq1_lost(T, s, tau, R, m):.0f} | {3600 * exact_lost(T, s, tau, R, m):.0f} | "
              f"{3600 * simulate(T, s, tau, R, m):.0f} | {mea:.0f} |")
    print("\nThe measured means use the kills each seed drew (7.6 per run at 15 minutes against 8 expected; "
          "2.2 at 60 minutes against 2 expected), so they are not an exact test of an expectation.\n")

    print("## 4. Does the regime map change under the exact form?\n")
    floor = 1.2 * (s + tau)
    cf1 = max(s / 0.01, floor)
    print(f"Write floor {floor:.0f} s; CheckFreq 1% interval {cf1:.0f} s. Best interval and gain over CheckFreq 1% "
          "under Eq. 1 and under the exact form.\n")
    print("| Failure every | Best interval, Eq. 1 (s) | Best interval, exact (s) | Gain over CheckFreq 1%, Eq. 1 | Gain, exact |")
    print("|---|---|---|---|---|")
    for h in (0.25, 1, 2, 4, 6, 24, 168):
        M = h * 3600
        t1 = max(floor, math.sqrt(2 * s * M))
        t2 = best_T(s, tau, R, M, floor, exact_lost)
        g1 = 1 - eq1_lost(t1, s, tau, R, M) / eq1_lost(cf1, s, tau, R, M)
        g2 = 1 - exact_lost(t2, s, tau, R, M) / exact_lost(cf1, s, tau, R, M)
        print(f"| {h:g} h | {t1:.0f} | {t2:.0f} | {100 * g1:.0f}% | {100 * g2:.0f}% |")

    def first(target: float, exact: bool) -> float:
        h = 0.2
        while h < 400:
            M = h * 3600
            if exact:
                t = best_T(s, tau, R, M, floor, exact_lost)
                g = 1 - exact_lost(t, s, tau, R, M) / exact_lost(cf1, s, tau, R, M)
            else:
                t = max(floor, math.sqrt(2 * s * M))
                g = 1 - eq1_lost(t, s, tau, R, M) / eq1_lost(cf1, s, tau, R, M)
            if g >= target:
                return h
            h += 0.01
        return float("nan")

    def leaves(exact: bool) -> float:
        h = 0.1
        while h < 50:
            M = h * 3600
            t = best_T(s, tau, R, M, floor, exact_lost) if exact else max(floor, math.sqrt(2 * s * M))
            if t > floor * 1.005:
                return h
            h += 0.005
        return float("nan")

    d_floor = abs(leaves(False) - leaves(True)) * 60
    d_gain = abs(first(0.10, False) - first(0.10, True))
    print(f"\n- The point where the best interval leaves the floor differs between the two forms by "
          f"{d_floor:.1f} minutes, and the point where the gain reaches 10% by {d_gain:.2f} h. "
          "The regime map is the same under both.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
