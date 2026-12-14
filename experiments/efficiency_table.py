"""Efficiency table for the paper: p50/p95 of the costs each policy pays, and peak memory.

Reads the Week 13 records (five seeds, four policies, two failure rates) and prints,
per policy, the median and 95th percentile of:
  - the training step time (steps that ran while no write was in flight, and while one was),
  - the stall per save (copy to host memory) and, separately, the wait for the previous write,
  - the background write time,
  - the restart time per kill (kill to the start of the first step after the restore),
and the peak host and GPU memory used while the policy ran (from the 10-second memory log).

    python experiments/efficiency_table.py results > results/paper/efficiency_table.md

Needs only the standard library.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

POLICIES = {
    "checkfreq-0-01": "CheckFreq 1%",
    "checkfreq-0-05": "CheckFreq 5%",
    "failure-aware": "Failure-aware",
    "dcp-64": "DCP every 64 steps",
}


def policy_of(name: str) -> str | None:
    for key, label in POLICIES.items():
        if name.startswith(key):
            return label
    return None


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def memory_log(seed_dir: Path) -> list[tuple[float, float, float]]:
    rows = []
    for f in seed_dir.glob("memory-*.csv"):
        with f.open() as fh:
            for r in csv.DictReader(fh):
                rows.append((float(r["time"]), float(r["host_used_mb"]), float(r["gpu_used_mb"])))
    return rows


def main(root: Path) -> None:
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    runs = defaultdict(int)
    for seed_dir in sorted((root / "w13").glob("seed*")):
        mem = memory_log(seed_dir)
        for rate in ("m900", "m3600"):
            for run in sorted((seed_dir / rate).glob("*")):
                label = policy_of(run.name)
                if label is None or not (run / "train.jsonl").exists():
                    continue
                runs[label] += 1
                a = acc[label]
                train = read(run / "train.jsonl")
                sup = read(run / "supervisor.jsonl")
                steps = sorted((e["t"], e["seconds"]) for e in train if e["event"] == "step_time")
                for e in train:
                    if e["event"] == "step_time":
                        a["step_writing" if e.get("writing") else "step_idle"].append(e["seconds"])
                    elif e["event"] == "stall_end":
                        waited = e.get("waited") or 0.0
                        a["stall"].append(e["stall"] - waited)
                        a["wait"].append(waited)
                    elif e["event"] == "write_end":
                        a["write"].append(e["write"])
                kills = [e["t"] for e in sup if e["event"] == "kill"]
                for k in kills:
                    nxt = next(((t, s) for t, s in steps if t > k), None)
                    if nxt is not None:
                        a["restart"].append(nxt[0] - nxt[1] - k)
                t0 = min(e["t"] for e in sup)
                t1 = max(e["t"] for e in sup + train)
                window = [m for m in mem if t0 <= m[0] <= t1]
                if window:
                    a["host_gb"].append(max(m[1] for m in window) / 1024)
                    a["gpu_gb"].append(max(m[2] for m in window) / 1024)

    print("# Efficiency table: what each policy costs, p50 and p95\n")
    print("Week 13 records, GPT-2 large on one T4, five seeds, both failure rates pooled.")
    print("Times in seconds; lower is better. Memory is the peak over the run (GB), then the "
          "largest of the per-run peaks. n is the number of samples behind each percentile.\n")
    print("| Policy | Runs | Step, no write in flight p50 / p95 | Step, write in flight p50 / p95 "
          "| Stall per save p50 / p95 (n) | Wait for previous write p50 / p95 | Write p50 / p95 (n) | Restart per kill p50 / p95 (n) "
          "| Peak host memory | Peak GPU memory |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label in POLICIES.values():
        a = acc[label]

        def pp(key: str, n: bool = False) -> str:
            xs = a[key]
            s = f"{pct(xs, 0.5):.2f} / {pct(xs, 0.95):.2f}"
            return s + (f" ({len(xs)})" if n else "")

        print(f"| {label} | {runs[label]} | {pp('step_idle')} | {pp('step_writing')} | {pp('stall', True)} | {pp('wait')} "
              f"| {pp('write', True)} | {pp('restart', True)} | {max(a['host_gb'], default=float('nan')):.1f} "
              f"| {max(a['gpu_gb'], default=float('nan')):.1f} |")
    print("\nStall is the copy to host memory alone; the wait for the previous write is its own column. Restart runs from the kill to "
          "the start of the first training step after the restore (process start, model build, "
          "reading the checkpoint).")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
