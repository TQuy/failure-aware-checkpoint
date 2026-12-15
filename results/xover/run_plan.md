# Crossover test: plan and predictions

This is the plan of the crossover test as it was written on 15 December 2026, before the runs were launched at 22:52 (GMT+09). It was committed together with the results, so the repository history cannot prove the order; the predictions below are the ones the table script `experiments/xover_table.py` compares against. The result is in `xover_table.md`.

The test was asked for by the paperreview.ai review of the paper: keep the model and the checkpointer fixed, change only how long a checkpoint takes to write, and sweep the checkpoint interval on both sides of the interval the cost model calls best.

## Design

**Workload.** GPT-2 small, batch 2, sequence 256, on one V100 per stream, checkpoints on the machine's own disk. The same settings as the laptop test.

**Write time.** Fast: the native write, 4.7 s in the pilot. Slow: the same write plus an injected delay of 20 s, so 24.7 s. The delay sits before the checkpoint becomes usable, as slower storage would.

**Intervals.** Fixed intervals, in steps. Fast write: 9 s (the model's best), 36 s and 108 s. Slow write: 36 s (just above its 30 s minimum) and 108 s. Two intervals are shared by both write times, so the effect of the write time is measured at the same interval.

**Failures.** One per 300 s on average, drawn from the seed; every cell of a seed sees the same failure times. Seeds 1 to 6 draw 4, 1, 7, 6, 3 and 3 failures in 20 minutes. This rate is a scaled-down test, not a realistic one.

**Per seed.** A 3-minute reference run without checkpoints, then the five cells for 20 minutes each, in an order that rotates by seed. Three streams run at once, one per GPU, two seeds each (GPU 0: seeds 1 and 4; GPU 1: 2 and 5; GPU 2: 3 and 6).

**Scoring.** The same accounting as every other run in the paper. Paired differences over seeds with a two-sided 95% t interval; an interval that contains 0 is "not separable".

## Predictions, fixed before the runs

Inputs from one pilot on GPU 2 (15 December, 22:40): step 0.0763 s, stall 0.127 s, write 4.7 s, restart 12.4 s per failure. Cost per save is the stall alone, as in the paper. Lost seconds per training hour:

| Cell | Interval (s) | Write (s) | Eq. 1 | Exact form (Appendix D) |
|---|---|---|---|---|
| f9 | 9 | 4.7 | 310 | 297 |
| f36 | 36 | 4.7 | 434 | 411 |
| f108 | 108 | 4.7 | 857 | 778 |
| s36 | 36 | 24.7 | 674 | 616 |
| s108 | 108 | 24.7 | 1097 | 960 |

Predicted differences (exact form; Eq. 1 in brackets):
- **Slow write minus fast write, same interval:** +206 s/h at 36 s (+240), +182 s/h at 108 s (+240).
- **Long interval minus best, fast write:** 108 s minus 9 s: +481 s/h (+547). 36 s minus 9 s: +113 s/h (+124); six seeds are not expected to separate this one.
- **Long interval minus short, slow write:** 108 s minus 36 s: +344 s/h (+424).

The pilot also showed steps about 5% slower while a write is active, which the model's cost per save leaves out. If that holds, the measured loss at 9 s will be above the prediction.

## Decision rule

- **The write-time effect is confirmed** if both "slow minus fast" intervals are above 0 and each contains its prediction, or its mean is within 30% of it.
- **The interval effect is confirmed** if "108 s minus 9 s" (fast) and "108 s minus 36 s" (slow) are above 0 and within 30% of the prediction or contain it.
- **Anything else is reported as a miss**, with the reason found, as the laptop test was.
- The comparison of 36 s with 9 s is reported with its interval whatever it shows.

## Known risks

- **Shared disk.** In the smoke test, three streams saving every 9 s at the same moment raised the write time from 4.7 s to about 7.5 s. The rotation by seed keeps the three 9-second cells at different times, but a 9-second cell still shares the disk with two lighter cells. The analysis reports the measured write time per cell.
- **Six seeds, few failures.** Seed 2 draws one failure. The predictions are expectations; the per-run model check uses each run's own failure times.
