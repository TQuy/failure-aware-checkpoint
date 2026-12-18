"""Offline analyses for the paper (11 December 2026). No new runs.

    python experiments/paper_analysis.py results > results/paper/paper_analysis.md

1. Held-out test (review point 5): the model's inputs are pooled from the
   Week 13 runs of seeds 1-3 only; the model then predicts every Week 13 run
   of seeds 4 and 5 (16 runs), part by part, without refitting.
2. Waiting term (review point 6): a save that comes before the previous
   write has finished waits for it. Per save, the wait is
   E[max(0, tau_i - k * s)], with tau_i drawn from the write times measured
   on seeds 1-3 and k * s the compute time between saves (k steps of s).
3. Regime map (review point 2, Figure 1): the model's predicted gain of the
   failure-aware rule over CheckFreq across failure rates and save costs,
   with the 59 s write floor drawn in.

Post-hoc labels (common lesson 4): the restart-aware cap was found while
reading the Week 13 runs (28 November); the waiting term was added on
11 December after the DCP runs of 3-4 December; dropping the slowdown term
from C follows the kill-free runs of 1 December. The held-out test uses
none of seeds 4-5 to set any input.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w13_table import POLICIES, RATES, find_cell, pooled_inputs, run_facts  # noqa: E402

FIT, TEST = (1, 2, 3), (4, 5)
KIND = {"cf1": "two-phase", "cf5": "two-phase", "fa": "two-phase", "dcp": "dcp"}
RATE = {900: "15 min", 3600: "60 min"}


def compute_gap(r: dict) -> float:
    """Compute time between saves: mean steps per interval times the clean step."""
    ks = r["interval_steps"][1:] or r["interval_steps"]
    return statistics.fmean(ks) * r["clean_step_s"]


def wait_per_save(gap: float, writes: list[float]) -> float:
    return statistics.fmean(max(0.0, w - gap) for w in writes)


def predict(r: dict, p: dict, writes: list[float], slowdown: bool) -> dict:
    T, W, k = r["interval_s"], r["wall_s"], r["kills"]
    C = p["stall"] + (p["slowdown"] * p["write"] if slowdown else 0.0)
    saves = W / T
    cap = p["write"] + T / 2
    return {
        "save": saves * C,
        "wait": saves * wait_per_save(compute_gap(r), writes),
        "redone_plain": k * cap,
        "redone": sum(min(u, cap) for u in r["since_resume"]),
        "restart": k * p["restore"],
    }


def measured(r: dict) -> dict:
    return {
        "save": r["stall_s"] - r["waited_s"] + r["slowdown_s"],
        "wait": r["waited_s"],
        "redone": r["redone_s"],
        "restart": r["restart_s"],
        "lost": r["lost_s"],
    }


def pct(a: float, b: float) -> str:
    return f"{100 * (a / b - 1):+.0f}%" if b else "–"


def held_out(runs: dict) -> None:
    fit = {k: pooled_inputs([r for (pol, _, s), r in runs.items() if KIND[pol] == k and s in FIT])
           for k in ("two-phase", "dcp")}
    writes = {k: [w for (pol, _, s), r in runs.items() if KIND[pol] == k and s in FIT for w in r["writes"]]
              for k in ("two-phase", "dcp")}
    print("## 1. Held-out test: inputs from seeds 1-3, predictions for seeds 4-5\n")
    print("Inputs pooled over the 24 Week 13 runs of seeds 1-3, fixed before looking at seeds 4-5:\n")
    print("| Input | Two-phase | DCP |")
    print("|---|---|---|")
    for key, label, fmt in [("stall", "Stall per save, median (s)", "{:.2f}"),
                            ("write", "Background write, mean (s)", "{:.0f}"),
                            ("slowdown", "Step slowdown while writing", "{:.1%}"),
                            ("restore", "Restart per kill R (s)", "{:.0f}")]:
        print(f"| {label} | {fmt.format(fit['two-phase'][key])} | {fmt.format(fit['dcp'][key])} |")
    print()
    print("Each run's own interval and kill times are given to the model; nothing else from seeds 4-5.\n")
    print("Seconds, summed over seeds 4 and 5. Saving excludes waiting; waiting is its own column.\n")
    print("| Rate | Policy | Kills | Saving, no slowdown term / with / measured | Waiting: model / measured | "
          "Redone: restart-aware / plain / measured | Restart: model / measured | "
          "Total: model / measured | Miss |")
    print("|---|---|---|---|---|---|---|---|---|")
    tot = {"model": 0.0, "plain": 0.0, "meas": 0.0}
    part = {key: [0.0, 0.0] for key in ("save", "wait", "redone", "redone_plain", "restart")}
    per_run = []
    for m in RATES:
        for pol, (label, _) in POLICIES.items():
            rs = [runs[pol, m, s] for s in TEST if (pol, m, s) in runs]
            k = KIND[pol]
            pa = [predict(r, fit[k], writes[k], slowdown=False) for r in rs]
            pb = [predict(r, fit[k], writes[k], slowdown=True) for r in rs]
            me = [measured(r) for r in rs]
            S = lambda xs, key: sum(x[key] for x in xs)  # noqa: E731
            model = S(pa, "save") + S(pa, "wait") + S(pa, "redone") + S(pa, "restart")
            plain = S(pa, "save") + S(pa, "wait") + S(pa, "redone_plain") + S(pa, "restart")
            meas = S(me, "lost")
            tot["model"] += model
            tot["plain"] += plain
            tot["meas"] += meas
            for key in part:
                part[key][0] += S(pa, key)
                part[key][1] += S(me, "redone" if key == "redone_plain" else key)
            for a, e, r in zip(pa, me, rs):
                per_run.append((a["save"] + a["wait"] + a["redone"] + a["restart"]) / e["lost"] - 1)
            print(f"| {RATE[m]} | {label} | {sum(r['kills'] for r in rs)} | "
                  f"{S(pa, 'save'):.0f} / {S(pb, 'save'):.0f} / {S(me, 'save'):.0f} | "
                  f"{S(pa, 'wait'):.0f} / {S(me, 'wait'):.0f} | "
                  f"{S(pa, 'redone'):.0f} / {S(pa, 'redone_plain'):.0f} / {S(me, 'redone'):.0f} | "
                  f"{S(pa, 'restart'):.0f} / {S(me, 'restart'):.0f} | "
                  f"{model:.0f} / {meas:.0f} | {pct(model, meas)} |")
    print()
    print(f"All 16 held-out runs together: model {tot['model']:.0f} s against measured {tot['meas']:.0f} s "
          f"({pct(tot['model'], tot['meas'])}); with the plain redone term {tot['plain']:.0f} s "
          f"({pct(tot['plain'], tot['meas'])}).")
    print("By part, all 16 runs: " + "; ".join(
        f"{key.replace('_', ' ')} {v[0]:.0f} / {v[1]:.0f} ({pct(v[0], v[1])})" for key, v in part.items()) + ".")
    a = sorted(abs(x) for x in per_run)
    print(f"Per run, the total misses by a median of {100 * statistics.median(a):.0f}% "
          f"(largest {100 * a[-1]:.0f}%).\n")


def waiting(runs: dict, root: Path) -> None:
    writes = {k: [w for (pol, _, s), r in runs.items() if KIND[pol] == k and s in FIT for w in r["writes"]]
              for k in ("two-phase", "dcp")}
    print("## 2. Waiting term (point 6)\n")
    print("Per save, the model waits E[max(0, tau - k s)] with tau drawn from the seed 1-3 write times. "
          "Seconds per 2-hour run.\n")
    print("| Run | Compute time between saves (s) | Saves | Waiting: model / measured |")
    print("|---|---|---|---|")
    rows = []
    for s in (1, 2, 3, 4, 5):
        for m in RATES:
            if ("dcp", m, s) in runs:
                rows.append((f"DCP 64 steps, seed {s}, {RATE[m]}", runs["dcp", m, s], "dcp"))
    for s in (1, 2, 3):
        d = root / "w14b" / f"seed{s}" / "m3600" / "dcp-86"
        if (d / "accounting.json").exists():
            rows.append((f"DCP 86 steps, seed {s}, 60 min (Week 14b)", run_facts(d), "dcp"))
    for s in (4, 5):
        for m in RATES:
            if ("cf1", m, s) in runs:
                rows.append((f"CheckFreq 1%, seed {s}, {RATE[m]}", runs["cf1", m, s], "two-phase"))
    tm = tw = 0.0
    for label, r, k in rows:
        gap = compute_gap(r)
        saves = r["wall_s"] / r["interval_s"]
        w = saves * wait_per_save(gap, writes[k])
        if k == "dcp" and ("seed 4" in label or "seed 5" in label or "86" in label):
            tm += w
            tw += r["waited_s"]
        print(f"| {label} | {gap:.0f} | {saves:.0f} | {w:.0f} / {r['waited_s']:.0f} |")
    print(f"\nRuns not used to draw the write times (seeds 4-5 and the 86-step runs): "
          f"model {tm:.0f} s against measured {tw:.0f} s ({pct(tm, tw)}).\n")


# ---------------------------------------------------------------- regime map

def lost_per_hour(T: float, C: float, tau: float, R: float, M: float) -> float:
    return 3600 * (C / T + (tau + T / 2 + R) / M)


def floor_s(stall: float, tau: float) -> float:
    return 1.2 * (stall + tau)


def fa_interval(C: float, stall: float, tau: float, M: float) -> float:
    return max(floor_s(stall, tau), math.sqrt(2 * C * M))


def cf_interval(stall: float, tau: float, budget: float) -> float:
    return max(stall / budget, floor_s(stall, tau))


def gain(C: float, tau: float, R: float, M: float, budget: float) -> float:
    a = lost_per_hour(cf_interval(C, tau, budget), C, tau, R, M)
    b = lost_per_hour(fa_interval(C, C, tau, M), C, tau, R, M)
    return 1 - b / a


def regime(runs: dict, out: Path) -> None:
    p = pooled_inputs([r for (pol, _, _), r in runs.items() if KIND[pol] == "two-phase"])
    C, tau, R = p["stall"], p["write"], p["restore"]
    fl = floor_s(C, tau)
    M_star = fl ** 2 / (2 * C)
    print("## 3. Regime map (point 2)\n")
    print(f"Measured two-phase costs, pooled over all 40 Week 13 runs: C = stall = {C:.2f} s "
          f"(no slowdown term), write {tau:.0f} s, restart {R:.0f} s.\n")
    print(f"Write floor: 1.2 x (stall + write) = {fl:.0f} s. Young's optimum sqrt(2 C M) rises above the floor "
          f"when M > floor^2 / (2 C) = {M_star:.0f} s ({M_star / 60:.0f} minutes).\n")
    print(f"CheckFreq 1% saves every max(C / 0.01, floor) = {cf_interval(C, tau, 0.01):.0f} s; "
          f"5%: {cf_interval(C, tau, 0.05):.0f} s. A fixed budget b is optimal only where "
          f"sqrt(2 C M) = C / b, that is M = C / (2 b^2): for 1% at C = {C:.2f} s, "
          f"M = {C / (2 * 0.01 ** 2) / 3600:.1f} h.\n")
    print("| Failure every | Failure-aware interval (s) | Predicted lost, CheckFreq 1% (s/h) | "
          "Failure-aware (s/h) | Gain over 1% | Gain over 5% |")
    print("|---|---|---|---|---|---|")
    for h in (0.25, 0.5, 1, 2, 6, 12, 24, 72, 168):
        M = h * 3600
        T = fa_interval(C, C, tau, M)
        a = lost_per_hour(cf_interval(C, tau, 0.01), C, tau, R, M)
        b = lost_per_hour(T, C, tau, R, M)
        print(f"| {h:g} h | {T:.0f} | {a:.0f} | {b:.0f} | {100 * gain(C, tau, R, M, 0.01):.0f}% | "
              f"{100 * gain(C, tau, R, M, 0.05):.0f}% |")
    print()
    for b_, lab in ((0.01, "1%"), (0.05, "5%")):
        for target in (0.05, 0.10):
            M = next((m for m in (60 * 1.02 ** i for i in range(800)) if gain(C, tau, R, m, b_) >= target), None)
            print(f"- Predicted gain over CheckFreq {lab} first reaches {100 * target:.0f}% at "
                  f"one failure every {M / 3600:.1f} h." if M else f"- never reaches {target}")
    print()
    figure(C, tau, R, out)


def figure(C: float, tau: float, R: float, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"
    seq = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab",
                                                    "#0d366b"])
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.linewidth": 0.6})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)

    # (a) map over failure interval and save cost, write time fixed
    Ms = np.logspace(np.log10(300), np.log10(14 * 86400), 220)
    Cs = np.logspace(np.log10(0.05), np.log10(30), 200)
    G = np.array([[100 * gain(c, tau, R, m, 0.01) for m in Ms] for c in Cs])
    hrs = Ms / 3600
    im = ax1.pcolormesh(hrs, Cs, G, cmap=seq, vmin=0, vmax=80, shading="auto", rasterized=True)
    cs = ax1.contour(hrs, Cs, G, levels=[5, 25, 50], colors=muted, linewidths=0.5)
    ax1.clabel(cs, fmt="%d%%", fontsize=6)
    fl_line = [floor_s(c, tau) ** 2 / (2 * c) / 3600 for c in Cs]
    ax1.plot(fl_line, Cs, color=ink, lw=1.2, ls="--")
    ax1.text(0.11, 0.08, "optimum on the\nwrite floor", color=ink, fontsize=6.5, transform=ax1.transAxes)
    cf_opt = [c / (2 * 0.01 ** 2) / 3600 for c in Cs]
    ax1.plot(cf_opt, Cs, color=orange, lw=1.2)
    ax1.text(0.55, 0.86, "1% budget\nis optimal", color=ink, fontsize=6.5, transform=ax1.transAxes)
    for h in (0.25, 1, 6, 24):
        ax1.plot(h, C, "o", ms=5, mfc="white" if h > 1 else ink, mec=ink, mew=1.0)
    ax1.annotate("GPT-2 large, T4\n(measured costs)", (1, C), (0.1, 1.9), fontsize=6.5, color=ink,
                 bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                 arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.5})
    ax1.set_xscale("log"), ax1.set_yscale("log")
    ax1.set_xlim(hrs[0], hrs[-1]), ax1.set_ylim(Cs[0], Cs[-1])
    ax1.set_xlabel("mean time between failures (hours)")
    ax1.set_ylabel("cost of one save C (s)")
    ax1.set_title(f"(a) MODEL PREDICTION: gain over CheckFreq 1%, write {tau:.0f} s", fontsize=8, color=ink, loc="left")
    cb = fig.colorbar(im, ax=ax1, shrink=0.9, pad=0.01)
    cb.set_label("gain (%)", fontsize=7), cb.ax.tick_params(labelsize=6, colors=muted)
    cb.outline.set_visible(False)

    # (b) gain against failure rate at the measured costs
    hh = np.logspace(np.log10(0.1), np.log10(168), 300)
    for b_, col, lab in ((0.01, blue, "vs CheckFreq 1%"), (0.05, orange, "vs CheckFreq 5%")):
        ax2.plot(hh, [100 * gain(C, tau, R, h * 3600, b_) for h in hh], color=col, lw=2, label=lab)
    # measured paired differences (Week 13, five seeds), sign flipped to a gain
    meas = {(0.25, 0.01): (2, 34.5 / 696 * 100), (1, 0.01): (-1, 19 / 275 * 100),
            (0.25, 0.05): (-1, 72 / 679 * 100), (1, 0.05): (5, 21 / 293 * 100)}
    for (h, b_), (g, half) in meas.items():
        col = blue if b_ == 0.01 else orange
        x = h * (0.92 if b_ == 0.01 else 1.08)
        ax2.errorbar(x, g, yerr=half, fmt="o", ms=4, color=col, mfc=col, mec="white", lw=1, capsize=2)
    # kill-free runs: saving part measured, failure part modelled (vs CheckFreq 1%)
    for h, g in ((6, 18), (24, 52)):
        ax2.plot(h, g, "D", ms=5, mfc="white", mec=blue, mew=1.4)
    ax2.axhline(0, color="#c3c2b7", lw=0.6)
    ax2.axvline(fl_h := floor_s(C, tau) ** 2 / (2 * C) / 3600, color=ink, lw=1, ls="--")
    ax2.text(fl_h * 1.1, 33, "optimum leaves\nthe write floor", fontsize=6.5, color=ink)
    ax2.set_xscale("log")
    ax2.set_xlim(0.1, 168), ax2.set_ylim(-15, 80)
    ax2.grid(True, which="major", color=grid, lw=0.5)
    ax2.set_xlabel("mean time between failures (hours)")
    ax2.set_ylabel("less lost time than CheckFreq (%)")
    ax2.set_title("(b) lines: MODEL PREDICTION; marks: measured", fontsize=8, color=ink, loc="left")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=False)
    ax2.text(8, 8, "diamonds: saving part\nmeasured without kills", fontsize=6, color=muted)
    for a in (ax1, ax2):
        a.tick_params(labelsize=7)
    out.mkdir(parents=True, exist_ok=True)
    # No creation date in the files, so a rerun gives byte-identical figures (checked by SHA256SUMS).
    fig.savefig(out / "fig1_regime_map.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "fig1_regime_map.png", dpi=200)


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
        28: 2.048, 29: 2.045, 30: 2.042, 40: 2.021}
T80 = {1: 1.376, 2: 1.061, 3: 0.978, 4: 0.941, 5: 0.920, 6: 0.906, 7: 0.896, 8: 0.889, 9: 0.883, 10: 0.879}


def t_at(table: dict, df: int) -> float:
    return table.get(df) or table[max(k for k in table if k <= df)] if df < 40 else table.get(df, 0.842 if table is T80 else 2.021)


def sample_size(runs: dict) -> None:
    """Smallest paired difference five seeds detect (two-sided 5%, 80% power), and seeds for 5%."""
    print("## 4. Sample-size limit of the Week 13 comparison\n")
    print("Paired differences over five seeds; detectable = (t_0.975 + t_0.80) x sd / sqrt(n), df = n - 1.\n")
    print("| Rate | Compared with | sd of paired difference (s/h) | Smallest detectable, n = 5 | Observed | "
          "Seeds needed for 5% |")
    print("|---|---|---|---|---|---|")
    for m in RATES:
        for b in ("cf1", "cf5"):
            d = [runs["fa", m, s]["lost_s_per_hour"] - runs[b, m, s]["lost_s_per_hour"] for s in (1, 2, 3, 4, 5)]
            base = statistics.fmean(runs[b, m, s]["lost_s_per_hour"] for s in (1, 2, 3, 4, 5))
            sd = statistics.stdev(d)
            mde = lambda n: (t_at(T975, n - 1) + t_at(T80, n - 1)) * sd / n ** 0.5  # noqa: E731
            need = next(n for n in range(2, 200) if mde(n) <= 0.05 * base)
            print(f"| {RATE[m]} | {POLICIES[b][0]} | {sd:.0f} | {mde(5):.0f} s/h ({100 * mde(5) / base:.0f}%) | "
                  f"{100 * statistics.fmean(d) / base:+.0f}% | {need} |")
    print()


def restart_cap_closed_form(runs: dict) -> None:
    """Expected restart cap under Poisson kills, without the kill times (added 15 December).

    Kills are fixed in wall-clock time, so a kill can land while the job is still
    restarting; it then redoes nothing. Otherwise the time u since the resume is
    exponential (memoryless), and E[min(u, a)] = (1 - exp(-lam a)) / lam. Together:
    E[redone per kill] = exp(-lam R) (1 - exp(-lam a)) / lam, with a = tau + T / 2.
    """
    p = pooled_inputs([r for (pol, _, _), r in runs.items() if KIND[pol] == "two-phase"])
    tau, R = p["write"], p["restore"]
    print("## 5. Restart cap in closed form (added 15 December)\n")
    print("Two-phase Week 13 runs, all five seeds. Per kill, plain: a = tau + T/2; trace cap: "
          "min(u, a) with the measured time u since the resume; closed form: "
          "exp(-lam R) (1 - exp(-lam a)) / lam, which needs no kill times. "
          f"tau = {tau:.0f} s, R = {R:.0f} s. Seconds, summed over runs.\n")
    print("| Rate | Kills | Kills during a restart (measured / expected) | Measured | Plain | Trace cap | Closed form |")
    print("|---|---|---|---|---|---|---|")
    for m in RATES:
        rs = [r for (pol, mm, _), r in runs.items() if mm == m and KIND[pol] == "two-phase"]
        lam = 1.0 / m
        k = sum(r["kills"] for r in rs)
        meas = sum(r["redone_s"] for r in rs)
        plain = sum(r["kills"] * (tau + r["interval_s"] / 2) for r in rs)
        trace = sum(min(u, tau + r["interval_s"] / 2) for r in rs for u in r["since_resume"])
        closed = sum(r["kills"] * math.exp(-lam * R) * (1 - math.exp(-lam * (tau + r["interval_s"] / 2))) / lam
                     for r in rs)
        zero = sum(u < 1 for r in rs for u in r["since_resume"])
        print(f"| {RATE[m]} | {k} | {zero} / {k * (1 - math.exp(-lam * R)):.1f} | {meas:.0f} | "
              f"{plain:.0f} ({pct(plain, meas)}) | {trace:.0f} ({pct(trace, meas)}) | {closed:.0f} ({pct(closed, meas)}) |")
    print()


def main(root: Path) -> None:
    runs = {}
    for s in (1, 2, 3, 4, 5):
        for m in RATES:
            for pol in POLICIES:
                d = find_cell(root, s, m, pol)
                if d is not None:
                    runs[pol, m, s] = run_facts(d)
    print("# Paper analyses: held-out test, waiting term, regime map\n")
    print(f"Week 13 runs found: {len(runs)} of 40. No new runs; everything below is computed from "
          "the existing records.\n")
    held_out(runs)
    waiting(runs, root)
    regime(runs, root / "paper")
    sample_size(runs)
    restart_cap_closed_form(runs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
