"""Build the Week 14 update tables from the 1 December runs.

    python experiments/w14_table.py results > results/w14/w14_table.md

Expects results/w14/large/m0/fixed-N[-r2]/ (GPT-2 large, no kills, fixed
intervals) and results/w14/small/m900/<cell>/ (GPT-2 small, one failure per
15 minutes), plus the Week 13 runs in results/w13/ for the model inputs.

1. Saving cost without kills. The model's inputs are the Week 13 pooled
   two-phase numbers, fixed before these runs. For each run the model
   predicts the saving cost per hour as 3600 C / T, with C = stall +
   slowdown x write (with the slowdown term) or C = stall (without it), and
   T the run's measured mean time between saves. Measured: stall plus
   slowdown, minus waiting for the previous write.
2. Rare failures. Lost time per hour at one failure per 6 and per 24 hours,
   with the saving part measured (part 1) and the failure part from the
   model, lam (tau + T/2 + R). CheckFreq sits at 17 steps; the failure-aware
   rule at 53 / 106 steps (with the slowdown term) or 42 / 83 (without).
3. GPT-2 small. The Week 13 model-against-measurement table for a second
   model size, with its inputs measured on its own three runs (one seed).
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w13_table import (POLICIES, RATES, find_cell, pooled_inputs, predict,  # noqa: E402
                       redone_restart_aware, run_facts)

LARGE = ["fixed-17", "fixed-42", "fixed-53", "fixed-83", "fixed-106", "fixed-17-r2"]
SMALL = ["cf1", "cf5", "fa"]
PICKS = {6: (53, 42), 24: (106, 83)}  # failure-aware steps with / without the slowdown term


def signed_slowdown(r: dict) -> float:
    """Extra step time while writing, keeping faster-than-clean steps as negative.

    The accounting's slowdown_s counts only steps slower than the clean mean
    (max(0, ...)), which adds the positive half of the step-time noise.
    """
    st = [e for e in r["events"] if e["event"] == "step_time"]
    return sum(e["seconds"] - r["clean_step_s"] for e in st if e["writing"])


def first_extra(r: dict) -> float:
    """How much longer the first save stalled than a later save (one-time cost)."""
    return sum(f - statistics.median(r["stalls"]) for f in r["first_stalls"])


def saving_measured(r: dict, steady: bool = False) -> float:
    """Stall plus signed slowdown, minus waiting; steady also drops the first save's extra stall."""
    return r["stall_s"] + signed_slowdown(r) - r["waited_s"] - (first_extra(r) if steady else 0.0)


def main(root: Path) -> None:
    w13 = [run_facts(d) for s in sorted(int(p.name[4:]) for p in (root / "w13").glob("seed*"))
           for m in RATES for pol in ("cf1", "cf5", "fa")
           if (d := find_cell(root, s, m, pol)) is not None]
    p13 = pooled_inputs(w13)

    large = {c: run_facts(root / "w14" / "large" / "m0" / c) for c in LARGE}
    lr = list(large.values())
    p14 = {"stall": statistics.median(s for r in lr for s in r["stalls"]),
           "write": statistics.fmean(w for r in lr for w in r["writes"]),
           "slowdown": statistics.fmean(r["slowdown_frac"] for r in lr)}
    p14["C"] = p14["stall"] + p14["slowdown"] * p14["write"]  # no kills, so no restore time

    print("# Week 14 update: runs of 1 December 2026\n")
    print("GPT-2 large and GPT-2 small on one NVIDIA T4, checkpoints over NFS to the storage machine, "
          "1-hour runs, one boot.\n")

    # 1. saving cost without kills
    print("## 1. GPT-2 large without kills: saving cost per hour\n")
    print(f"Model inputs (Week 13, fixed in advance): stall {p13['stall']:.2f} s, write {p13['write']:.0f} s, "
          f"slowdown {p13['slowdown']:.1%}; C = {p13['C']:.2f} s with the slowdown term, "
          f"{p13['stall']:.2f} s without.")
    print(f"Same inputs measured on these six runs: stall {p14['stall']:.2f} s, write {p14['write']:.0f} s, "
          f"slowdown {p14['slowdown']:.1%}, C = {p14['C']:.2f} s.\n")
    print("Measured = stall + slowdown − waiting, per hour. Slowdown keeps its sign (steps faster than "
          "the clean mean count as negative). The steady column also removes the first save's extra stall "
          "(about 4 s, paid once per process, not per hour); the model describes the steady state.\n")
    print("| Interval (steps) | Saves | Time between saves (s) | Slowdown, signed / clipped (s) | "
          "Measured (s/h) | Measured, steady (s/h) | Model with term (s/h) | Model without term (s/h) |")
    print("|---|---|---|---|---|---|---|---|")
    for c, r in large.items():
        h = r["wall_s"] / 3600
        meas, steady = saving_measured(r) / h, saving_measured(r, steady=True) / h
        w, wo = 3600 * p13["C"] / r["interval_s"], 3600 * p13["stall"] / r["interval_s"]
        label = c.removeprefix("fixed-").replace("-r2", ", repeat")
        print(f"| {label} | {r['saves']} | {r['interval_s']:.0f} | {signed_slowdown(r):+.1f} / {r['slowdown_s']:.1f} | "
              f"{meas:.1f} | {steady:.1f} | {w:.1f} ({100 * (w / steady - 1):+.0f}%) | "
              f"{wo:.1f} ({100 * (wo / steady - 1):+.0f}%) |")
    print("\nThe percentages compare the model with the steady measurement.\n")

    # 2. rare failures
    print("## 2. Rare failures: lost time per hour with the saving part measured\n")
    print(f"Failure part from the model: lam (tau + T/2 + R), tau = {p13['write']:.0f} s, R = {p13['restore']:.0f} s "
          "(Week 13). The saving part is the steady measurement of section 1. "
          "CheckFreq's 17 steps is the mean of the two 17-step runs.\n")
    print("| Failure every | Slowdown term | Failure-aware (steps) | CheckFreq 1% (s/h) | Failure-aware (s/h) | "
          "Gain, measured saving | Gain, model only (same term) |")
    print("|---|---|---|---|---|---|---|")

    def lost(runs: list[dict], hours: float, model_save: bool, with_term: bool) -> float:
        lam = 1 / (hours * 3600)
        T = statistics.fmean(r["interval_s"] for r in runs)
        if model_save:
            save = 3600 * (p13["C"] if with_term else p13["stall"]) / T
        else:
            save = statistics.fmean(saving_measured(r, steady=True) / (r["wall_s"] / 3600) for r in runs)
        return save + 3600 * lam * (p13["write"] + T / 2 + p13["restore"])

    cf = [large["fixed-17"], large["fixed-17-r2"]]
    for hours, picks in PICKS.items():
        for with_term, k in zip((True, False), picks):
            fa = [large[f"fixed-{k}"]]
            lc, lf = lost(cf, hours, False, with_term), lost(fa, hours, False, with_term)
            mc, mf = lost(cf, hours, True, with_term), lost(fa, hours, True, with_term)
            print(f"| {hours} h | {'yes' if with_term else 'no'} | {k} | {lc:.0f} | {lf:.0f} | "
                  f"{100 * (lc - lf) / lc:.0f}% | {100 * (mc - mf) / mc:.0f}% |")
    print("\nThe model-only gain here uses each run's measured interval, so it can differ by a point or two "
          "from the Week 13 ablation, which used whole-step intervals.\n")

    # 3. GPT-2 small
    small = {}
    for pol in SMALL:
        d = root / "w14" / "small" / "m900" / POLICIES[pol][1].format(m=900)
        small[pol] = run_facts(d)
    ps = pooled_inputs(list(small.values()))
    print("## 3. GPT-2 small at one failure per 15 minutes (one seed, shared kill times)\n")
    print(f"Inputs measured on these three runs: step {statistics.fmean(r['clean_step_s'] for r in small.values()):.2f} s, "
          f"stall {ps['stall']:.2f} s, write {ps['write']:.1f} s, slowdown {ps['slowdown']:.1%}, "
          f"C = {ps['C']:.2f} s, restart {ps['restore']:.0f} s per kill.\n")
    print("| Policy | Kills | Interval (steps) | Lost s/h | Saving: model / measured | Redone: model / measured | "
          "Redone, restart-aware | Restart: model / measured | Total: model / measured |")
    print("|---|---|---|---|---|---|---|---|---|")
    for pol, r in small.items():
        pr = predict(r, ps, 900)
        ra = redone_restart_aware(r, ps)
        ms = r["stall_s"] + signed_slowdown(r)
        tot = sum(pr.values())
        iv = r["interval_steps"][1:] or r["interval_steps"]
        pct = lambda a, b: f"{100 * (a / b - 1):+.0f}%"  # noqa: E731
        print(f"| {POLICIES[pol][0]} | {r['kills']} | {min(iv)}–{max(iv)} | {r['lost_s_per_hour']:.0f} | "
              f"{pr['save']:.0f} / {ms:.0f} | {pr['redone']:.0f} / {r['redone_s']:.0f} ({pct(pr['redone'], r['redone_s'])}) | "
              f"{ra:.0f} ({pct(ra, r['redone_s'])}) | {pr['restart']:.0f} / {r['restart_s']:.0f} | "
              f"{tot:.0f} / {r['lost_s']:.0f} ({pct(tot, r['lost_s'])}) |")
    print()

    # 4. Week 13 ablation, remeasured
    print("## 4. The Week 13 saving-cost ablation, remeasured (seconds, summed over five seeds)\n")
    print("`w13_ablation.md` compared the model with the accounting's clipped slowdown and counted the first "
          "save of every life (each restore starts a new life with a long first stall). Here the slowdown keeps "
          "its sign and the steady column removes the first saves' extra stall.\n")
    print("| Rate | Policy | Measured, clipped | Measured, signed | Measured, steady | Model without term | "
          "Model with term |")
    print("|---|---|---|---|---|---|---|")
    for m in RATES:
        for pol in ("cf1", "cf5", "fa"):
            rs = [r for r in w13 if r["dir"].parts[-2] == f"m{m}"
                  and r["dir"].name == POLICIES[pol][1].format(m=m)]
            clip = sum(r["stall_s"] + r["slowdown_s"] - r["waited_s"] for r in rs)
            sgn = sum(saving_measured(r) for r in rs)
            std = sum(r["stall_s"] + signed_slowdown(r) - r["waited_s"]
                      - sum(f - p13["stall"] for f in r["first_stalls"]) for r in rs)
            p0 = sum(r["wall_s"] * p13["stall"] / r["interval_s"] for r in rs)
            p1 = sum(r["wall_s"] * p13["C"] / r["interval_s"] for r in rs)
            print(f"| {m // 60} min | {POLICIES[pol][0]} | {clip:.0f} | {sgn:.0f} | {std:.0f} | "
                  f"{p0:.0f} ({100 * (p0 / std - 1):+.0f}%) | {p1:.0f} ({100 * (p1 / std - 1):+.0f}%) |")
    print()

    # 5. checks
    allr = {**{f"large {c}": r for c, r in large.items()}, **{f"small {p}": r for p, r in small.items()}}
    print("## Checks\n")
    print("- Accounting residual (lost minus its parts): " + ", ".join(
        f"{k} {r['residual_s']:+.1f} s" for k, r in allr.items()) + ".")
    print("  In the kill-free runs it is the end of the run: the 1-hour limit stops training while a background "
          "write is in flight, and the process waits for that write before it exits. It is not part of the "
          "saving cost per hour.")
    s17 = [large["fixed-17"]["clean_step_s"], large["fixed-17-r2"]["clean_step_s"]]
    print(f"- Step-time drift over the boot: the two 17-step runs at the start and end have clean steps of "
          f"{s17[0]:.3f} and {s17[1]:.3f} s ({100 * (s17[1] / s17[0] - 1):+.1f}%).")
    print(f"- Kills before the first step: {sum(r['early_kills'] for r in allr.values())}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
