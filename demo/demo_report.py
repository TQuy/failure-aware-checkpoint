"""Live narration and final table for the 3-minute demo.

    python demo/demo_report.py live RUN_DIR LABEL   # follow one run, print plain lines
    python demo/demo_report.py table DIR_A LABEL_A DIR_B LABEL_B

`live` reads the two record files the run writes (train.jsonl and
supervisor.jsonl) and prints one readable line per event: the measured stall
and write time, the interval the rule chose, each kill, each restore, and
whether the losses recomputed after a restore equal the losses logged before
the kill. `table` runs the accounting on both runs and prints the comparison
of measured and predicted lost time.
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

from facp.accounting import account
from facp.record import read


def _events(path: Path) -> list[dict]:
    return list(read(path)) if path.exists() else []


def _fmt_t(t: float, t0: float) -> str:
    return f"[{t - t0:5.1f}s]"


def live(run_dir: Path, label: str, poll: float = 0.3) -> int:
    """Follow the records until the supervisor reports run_end."""
    tr, sp = run_dir / "train.jsonl", run_dir / "supervisor.jsonl"
    seen_t, seen_s = 0, 0
    t0 = None
    losses: dict[int, float] = {}      # step -> loss logged in an earlier life
    life_losses: dict[int, float] = {}  # steps logged in the current life
    restored_from = None
    checked = False
    told_interval = False
    told_write = False
    print(f"=== {label} ===", flush=True)
    while True:
        sup = _events(sp)
        trn = _events(tr)
        merged = [(e["t"], 0, e) for e in sup[seen_s:]] + [(e["t"], 1, e) for e in trn[seen_t:]]
        seen_s, seen_t = len(sup), len(trn)
        for _, src, e in sorted(merged, key=lambda x: (x[0], x[1])):
            if t0 is None:
                t0 = e["t"]
            ts = _fmt_t(e["t"], t0)
            ev = e["event"]
            if ev == "kill":
                print(f"{ts} KILL (SIGKILL) at {e['at']:.0f}s: the process is gone", flush=True)
                losses.update(life_losses)
                life_losses = {}
                restored_from = None
                checked = False
                told_interval = False
            elif ev == "restore":
                if e["found"]:
                    restored_from = e["step"]
                    print(f"{ts} RESTART: restored checkpoint of step {e['step']} in {e['seconds']:.1f}s", flush=True)
                else:
                    print(f"{ts} START: no checkpoint yet, training from step 0", flush=True)
            elif ev == "loss":
                life_losses[e["step"]] = e["loss"]
                if restored_from is not None and not checked and e["step"] > restored_from:
                    if e["step"] in losses:
                        d = abs(e["loss"] - losses[e["step"]])
                        print(f"{ts}   step {e['step']}: recomputed loss {e['loss']:.6f}, "
                              f"logged before the kill {losses[e['step']]:.6f}, "
                              f"difference {d:.1e}", flush=True)
                        checked = True
                if e["step"] % 100 == 0:
                    print(f"{ts} step {e['step']:4d}  loss {e['loss']:.4f}", flush=True)
            elif ev == "write_end" and not told_write:
                told_write = True
                print(f"{ts} first checkpoint finished: write time tau = {e['write']:.2f}s", flush=True)
            elif ev == "interval":
                c = e.get("costs")
                if c and not told_interval:
                    told_interval = True
                    print(f"{ts} measured stall s = {c['stall']:.2f}s, write tau = {c['write']:.2f}s, "
                          f"step = {c['step']:.3f}s -> rule chose a checkpoint every "
                          f"{e['steps']} steps ({e['steps'] * c['step']:.1f}s)", flush=True)
            elif ev == "run_end":
                print(f"{ts} run finished", flush=True)
                _verify(trn)
                return 0
        time.sleep(poll)


def _verify(trn: list[dict]) -> None:
    """Compare every step computed twice: once before a kill, once after the restore.

    The first step after a restore tests the restored state directly. Later redone steps
    can drift a little, because some GPU kernels do not add numbers in a fixed order.
    """
    first: dict[int, float] = {}
    restored: int | None = None
    pairs, same, worst, first_after = 0, 0, 0.0, []
    for e in trn:
        if e["event"] == "restore" and e.get("found"):
            restored = e["step"]
        if e["event"] != "loss":
            continue
        if e["step"] in first:
            pairs += 1
            d = abs(e["loss"] - first[e["step"]])
            same += d == 0.0
            worst = max(worst, d)
            if restored is not None and e["step"] == restored + 1:
                first_after.append(d)
        else:
            first[e["step"]] = e["loss"]
    fa = max(first_after, default=0.0)
    state = "state restored correctly" if fa < 1e-4 else "CHECK: first step after a restore differs"
    print(f"RESTORE CHECK: first step after each restore matches its logged loss to {fa:.0e} ({state}). "
          f"All {pairs} redone steps: {same} identical, largest drift {worst:.1e} "
          f"(non-deterministic GPU kernels).", flush=True)


def inputs_from_run(d: Path) -> dict:
    """Cost-model inputs measured from one run's own record."""
    acc = account(d / "train.jsonl", d / "supervisor.jsonl")
    ev = list(read(d / "train.jsonl"))
    sup = list(read(d / "supervisor.jsonl"))
    lives: list[list[dict]] = []
    for e in ev:
        if e["event"] == "start" or not lives:
            lives.append([])
        lives[-1].append(e)
    gaps, stalls = [], []
    for life in lives:
        s = [e for e in life if e["event"] == "stall_end"]
        gaps += [b["t"] - a["t"] for a, b in zip(s, s[1:])]
        stalls += [e["stall"] - e["waited"] for e in s[1:] or s]
    by_inc = {life[0].get("incarnation"): life for life in lives if life[0]["event"] == "start"}
    since = []
    for k in (e for e in sup if e["event"] == "kill"):
        first = next((e for e in by_inc.get(k["incarnation"], []) if e["event"] == "step_time"), None)
        since.append(max(0.0, k["t"] - (first["t"] - first["seconds"])) if first else 0.0)
    since = since[acc.get("early_kills", 0):]
    steps = [e for e in ev if e["event"] == "step_time"]
    clean = [e["seconds"] for e in steps if not e["writing"]]
    writing = [e["seconds"] for e in steps if e["writing"]]
    writes = [e["write"] for e in ev if e["event"] == "write_end"]
    slow = max(0.0, statistics.fmean(writing) / statistics.fmean(clean) - 1) if writing else 0.0
    tau = statistics.fmean(writes)
    stall = statistics.median(stalls)
    # the interval the policy chose (steps x clean step time), from its decisions after the costs were known
    chosen = [e["steps"] * e["costs"]["step"] for e in ev if e["event"] == "interval" and e.get("costs")]
    T = statistics.fmean(chosen) if chosen else (statistics.fmean(gaps) if gaps else float("nan"))
    k = acc["kills"]
    R = acc["restart_s"] / k if k else 0.0
    C = stall + slow * tau
    return {
        "acc": acc, "T": T, "tau": tau, "stall": stall, "slow": slow, "R": R, "C": C, "k": k,
        "saves": len(writes),
        "pred_save": (acc["wall_s"] - acc["restart_s"] - acc["redone_s"]) * C / T,
        "pred_redone": k * (tau + T / 2),
        "pred_redone_aware": sum(min(u, tau + T / 2) for u in since),
        "pred_restart": k * R,
    }


def table(dirs: list[tuple[Path, str]]) -> int:
    res = [(label, inputs_from_run(d)) for d, label in dirs]
    w = 15
    print()
    print("RESULT: measured against the cost model (seconds of GPU time lost)")
    print()
    head1 = f"{'':28s}" + "".join(f"{lab:^{2 * w + 1}s}" for lab, _ in res)
    head2 = f"{'':28s}" + "".join(f"{'measured':>{w}s}{'model':>{w + 1}s}" for _ in res)
    print(head1)
    print(head2)
    print("-" * len(head2))

    def row(name, vals):
        print(f"{name:28s}" + "".join(f"{m:>{w}s}{p:>{w + 1}s}" for m, p in vals))

    f = lambda x: f"{x:.1f}"  # noqa: E731
    row("checkpoint every (s)", [(f(r["T"]), "") for _, r in res])
    row("kills / saves", [(f"{r['k']} / {r['saves']}", "") for _, r in res])
    row("redone work, plain model", [(f(r["acc"]["redone_s"]), f(r["pred_redone"])) for _, r in res])
    row("redone, restart-aware", [(f(r["acc"]["redone_s"]), f(r["pred_redone_aware"])) for _, r in res])
    row("saving (stall+slowdown)", [(f(r["acc"]["stall_s"] + r["acc"]["slowdown_s"]), f(r["pred_save"])) for _, r in res])
    row("restart", [(f(r["acc"]["restart_s"]), f(r["pred_restart"])) for _, r in res])
    row("TOTAL LOST", [(f(r["acc"]["lost_s"]),
                        f(r["pred_save"] + r["pred_redone_aware"] + r["pred_restart"])) for _, r in res])
    print("-" * len(head2))
    for lab, r in res:
        err = r["pred_redone_aware"] - r["acc"]["redone_s"]
        print(f"{lab}: restart-aware redone work is off by {err:+.1f}s "
              f"({100 * err / max(r['acc']['redone_s'], 1e-9):+.0f}%); accounting residual {r['acc']['residual_s']:+.1f}s")
    if len(res) == 2:
        a, b = res
        print(f"Both runs saw the same 2 kill times: {a[0]} lost {a[1]['acc']['lost_s']:.1f}s, "
              f"{b[0]} {b[1]['acc']['lost_s']:.1f}s. One run each (n = 1): this shows the mechanism, "
              f"not which rule is better. On GPT-2 large over 5 seeds the rules were not separable.")
    print("Model inputs (stall, write, restart) are measured on the same short run, so this is a fit check, not a forecast.\n"
          "With only 2 kills, where a kill lands inside a long interval decides the redone work; the paper's "
          "3-4% comes from 24-63 failures.")
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["live"]:
        return live(Path(argv[1]), argv[2])
    if argv[:1] == ["table"]:
        return table([(Path(argv[1]), argv[2]), (Path(argv[3]), argv[4])])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
