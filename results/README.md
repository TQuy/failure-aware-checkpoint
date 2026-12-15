# Baseline results, 15–16 November 2026

GPT-2 large on one NVIDIA T4 (n1-standard-8, 30 GB), checkpoints written over
NFS to a separate storage machine, one failure per hour on average, 2-hour runs.
`pairN/results/seedN/` is the matrix of seed N; `pairN/results/rerun-seedN/` is
the DCP rerun of 16 November, which replaces `seedN/dcp-46`.

`seedN/dcp-46` is kept only as a record of a fault: those runs never deleted old
DCP checkpoints, filled the storage disk and trained on without checkpoints
(fixed in ff0fed0). Do not use their numbers.

`baseline_table.md` is built by `python experiments/baseline_table.py results`.
Each cell folder holds the supervisor's kill record, the training record
(losses, step times, saves), the training log and the accounting.

## Week 13 validation, 26–27 November 2026

`w13/seedN/` holds seed N of the Week 13 matrix: the same model, machines and
storage, both failure rates (`m900/`, `m3600/`), four policies each
(CheckFreq 1% and 5% with the first-stall fix, DCP every 64 steps, the
failure-aware rule), 2-hour runs, kill times shared within a seed and a rate.
Seeds 1 and 5 were stopped once by the cloud provider; the folders ending in
`-aborted-*` and the second `ref-`/`warmup-` folders come from that, and the
unfinished group was rerun on the new boot. Only folders whose `cell.txt` says
`finished:` are used.

`w13/w13_table.md` is built by `python experiments/w13_table.py results`.

## Week 14 update runs, 1 December 2026

`w14/large/m0/fixed-N/` holds GPT-2 large without kills, the two-phase
checkpointer at a fixed interval of N steps, 1-hour runs (17, 42, 53, 83,
106 and a repeated 17, `fixed-17-r2`, to check step-time drift). `w14/small/m900/`
holds GPT-2 small (batch 16) at one failure per 15 minutes: CheckFreq 1% and 5%
and the failure-aware rule, one seed, shared kill times. Both ran on one boot of
pair 1 with no spot stop.

`w14/w14_table.md` is built by `python experiments/w14_table.py results`. It
also remeasures the Week 13 saving-cost ablation: the accounting's
`slowdown_s` counts only steps slower than the clean mean, which adds the
positive half of the step-time noise, and every life's first save stalls
about 5 s. The table keeps the slowdown's sign and reports the first save
separately. `w13/w13_ablation.md` is kept as it was written; read its section 2
together with section 4 of `w14_table.md`.

In the kill-free runs the accounting residual (up to 18 s) is the end of the
run: the 1-hour limit stops training while a write is in flight and the
process waits for it before exiting.

## Week 14b review runs, 3 December 2026

`w14b/seedN/` holds seed N of the runs asked for by the 3 December review,
each seed on its own pair and boot, with the same kill times as the Week 13
run of that seed and rate: the failure-aware rule without the slowdown term
(`m900/failure-aware-noslow-900`) and with the restore guard
(`m900/failure-aware-guard-900`) at one failure per 15 minutes, and DCP
every 86 steps (`m3600/dcp-86`) at one per hour. Lost time is measured
against each boot's own reference run.

`w14b/w14b_table.md` is built by `python experiments/w14b_table.py results`.
It compares each new run with the Week 13 run of the same seed and rate, and
tests the restart-aware model on the new runs with the Week 13 inputs.

## Crossover test, 15–16 December 2026

`xover/seedN/` holds seed N of the test asked for by the paperreview.ai
review: GPT-2 small on one NVIDIA V100 (32 GB, local disk), one failure per
300 s on average, 20 minutes per run. Each seed has a 3-minute reference run
(`ref`) and five cells with a fixed interval: `f9`, `f36`, `f108` (native
write, about 4.8 s) and `s36`, `s108` (the same write plus a 20 s delay
injected with `FACP_WRITE_DELAY` before the checkpoint becomes usable). All
cells of a seed see the same kill times. Three streams ran at once, one per
GPU, two seeds each; the order of the cells rotates by seed.

`xover/xover_table.md` is built by `python experiments/xover_table.py
results/xover`. It compares the measured loss and the paired differences
with the predictions fixed before the runs, checks the model part by part,
and gives the post hoc model with the measured inputs. Home-directory paths
in the records were shortened to relative ones; nothing else was edited.
