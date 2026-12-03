"""Lost-time accounting from the execution record.

Lost time is computed from timestamps the policy did not choose:

    lost = (run time after the first step began) - useful steps x clean step time

and split into four parts that should add up to it:

- stall: the training loop blocked by saves that were kept;
- slowdown: extra step time while a background write ran, on kept steps;
- redone: for each kill, the time from the end of the restored step to the
  kill (the age of the newest finished checkpoint at the failure);
- restart: from each kill to the start of the first step after restore
  (or to the next kill, if that comes first).

A kill before the run's very first step (while the model is still loading)
cannot depend on the policy, because no checkpoint exists yet. Those lives
are left out of the run and counted in `early_kills`; the run starts at its
first real step, as it does without such a kill.

The residual (lost minus the four parts) is reported, not hidden; a large
residual means the accounting is missing something.

    python -m facp.accounting run/
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from facp.record import read


def account(train_record: str | Path, supervisor_record: str | Path,
            clean_step: float | None = None) -> dict:
    sup = list(read(supervisor_record))
    events = list(read(train_record))

    start = next(e for e in sup if e["event"] == "run_start")
    end = next((e for e in sup if e["event"] == "run_end"), None)
    if end is None:
        raise ValueError("run has no run_end event; it did not finish")
    kills = [e for e in sup if e["event"] == "kill"]

    # split the training record into incarnations at each process start
    incarnations: list[list[dict]] = []
    for e in events:
        if e["event"] == "start" or not incarnations:
            incarnations.append([])
        incarnations[-1].append(e)

    times = [e for e in events if e["event"] == "step_time"]
    if not times:
        raise ValueError("no steps recorded")
    if clean_step is None:
        # the mean, not the median: useful time is a sum of step times
        clean = [e["seconds"] for e in times if not e["writing"]]
        clean_step = statistics.fmean(clean)

    # lives killed before the run's first step: no policy has acted yet
    early = 0
    while incarnations and not any(e["event"] == "step_time" for e in incarnations[0]):
        incarnations.pop(0)
        early += 1
    kills = kills[early:]

    first_step = next(e for e in incarnations[0] if e["event"] == "step_time")
    origin = first_step["t"] - first_step["seconds"]
    wall = end["t"] - origin
    startup = origin - start["t"]

    def later(i: int, event: str) -> dict | None:
        """The first `event` in a life after life i (a life may be killed before it logs one)."""
        return next((e for inc in incarnations[i + 1:] for e in inc if e["event"] == event), None)

    last_steps = [e["step"] for e in incarnations[-1] if e["event"] == "step_time"]
    if last_steps:
        final_step = max(last_steps)
    else:
        # the run ended after the last kill but before the new life took a step:
        # the progress kept is the step it restored (or, if the restore never
        # finished, the newest checkpoint written before that kill)
        restored = next((e for e in incarnations[-1] if e["event"] == "restore"), None)
        if restored is not None:
            final_step = restored["step"]
        else:
            last_kill_t = start["t"] + kills[-1]["at"] if kills else end["t"]
            final_step = max((e["step"] for e in events if e["event"] == "write_end" and e["t"] < last_kill_t),
                             default=0)
    useful = final_step * clean_step
    lost = wall - useful

    stall = slowdown = redone = restart = 0.0
    for i, inc in enumerate(incarnations):
        restore = later(i, "restore")
        kept_upto = restore["step"] if restore is not None else final_step
        steps = {e["step"]: e for e in inc if e["event"] == "step_time"}
        killed = i < len(kills)
        for e in inc:
            # the save taken at the kept step stalls after that step ended, so in a
            # killed life it falls inside the redone window and is counted there
            if e["event"] == "stall_end" and (e["step"] < kept_upto or (e["step"] == kept_upto and not killed)):
                stall += e["stall"]
            if e["event"] == "step_time" and e["step"] <= kept_upto and e["writing"]:
                slowdown += max(0.0, e["seconds"] - clean_step)
        if i < len(kills):
            kill_t = start["t"] + kills[i]["at"]
            anchor = steps.get(kept_upto)
            if anchor is not None:
                redone += kill_t - anchor["t"]
            elif steps:
                # nothing new was kept in this life: every step here is redone
                first_here = min(steps.values(), key=lambda e: e["step"])
                redone += kill_t - (first_here["t"] - first_here["seconds"])
            nxt = later(i, "step_time")
            if nxt is not None:
                resumed = nxt["t"] - nxt["seconds"]
                if i + 1 < len(kills):  # killed again before a step: count up to that kill
                    resumed = min(resumed, start["t"] + kills[i + 1]["at"])
                restart += max(0.0, resumed - kill_t)
            elif i + 1 == len(kills):
                # no step after the last kill: the run ended while restarting
                restart += max(0.0, end["t"] - kill_t)

    hours = wall / 3600.0
    parts = {"stall": stall, "slowdown": slowdown, "redone": redone, "restart": restart}
    return {
        "wall_s": wall,
        "startup_s": startup,
        "kills": len(kills),
        "early_kills": early,
        "final_step": final_step,
        "clean_step_s": clean_step,
        "lost_s": lost,
        "lost_s_per_hour": lost / hours,
        **{f"{k}_s": v for k, v in parts.items()},
        "residual_s": lost - sum(parts.values()),
        "saves": sum(1 for e in events if e["event"] == "write_end"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="directory holding train.jsonl and supervisor.jsonl")
    p.add_argument("--clean-step", type=float, help="clean step time from a reference run on the same boot")
    args = p.parse_args(argv)
    d = Path(args.run_dir)
    result = account(d / "train.jsonl", d / "supervisor.jsonl", args.clean_step)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
