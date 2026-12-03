Seeds with all three new runs finished: 1, 2, 3.

Kill times identical to the Week 13 run of the same seed and rate: yes.

## 1. Point 3: the fixed failure-aware rule, one failure per 15 minutes

Lost GPU-seconds per training hour. Week 13 rows and new rows share kill times but not the boot.

| Policy | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| CheckFreq 1% (Week 13) | 894 | 302 | 896 | 697 |
| CheckFreq 5% (Week 13) | 893 | 281 | 926 | 700 |
| Failure-aware (Week 13) | 866 | 283 | 856 | 668 |
| Failure-aware, no slowdown term (new) | 819 | 305 | 862 | 662 |
| Failure-aware, restore guard (new) | 787 | 312 | 939 | 679 |
| Kills in the run | 10 | 4 | 10 | |

| Run | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Clean step, Week 13 boot (s) | 4.32 | 4.11 | 4.13 |
| Clean step, new boot (s) | 4.50 | 4.41 | 4.29 |
| Interval chosen, Failure-aware (Week 13) (steps) | 16–30 | 17–18 | 10–18 |
| Interval chosen, No slowdown term (steps) | 16–17 | 16–17 | 10–18 |
| Interval chosen, Restore guard (steps) | 16–18 | 16–17 | 10–17 |
| Interval chosen, CheckFreq 1% (Week 13) (steps) | 17–19 | 18–19 | 10–19 |

Paired differences over shared kill times (first minus second, seconds per hour, mean [95% interval]). They include the boot-to-boot difference.

- Failure-aware, no slowdown term minus CheckFreq 1%: -35 [-131, +61] (n = 3; -5% of CheckFreq 1%)
- Failure-aware, no slowdown term minus CheckFreq 5%: -38 [-171, +95] (n = 3; -5% of CheckFreq 5%)
- Failure-aware, no slowdown term minus Failure-aware: -6 [-96, +84] (n = 3; -1% of Failure-aware)
- Failure-aware, restore guard minus CheckFreq 1%: -18 [-213, +177] (n = 3; -3% of CheckFreq 1%)
- Failure-aware, restore guard minus CheckFreq 5%: -21 [-205, +164] (n = 3; -3% of CheckFreq 5%)
- Failure-aware, restore guard minus Failure-aware: +11 [-193, +216] (n = 3; +2% of Failure-aware)

Interval decisions after the first save, and the flaw the fixes address (an interval of 25 steps or more):

| Rule | Decisions | 25 steps or more | Slowdown estimate 5% or more | Mean interval (steps) |
|---|---|---|---|---|
| Failure-aware (Week 13) | 265 | 7 | 9 | 17.6 |
| No slowdown term | 269 | 0 | 0 | 16.6 |
| Restore guard | 267 | 0 | 0 | 16.7 |

Guard check: 16 decisions fell within 30 steps after a restore; 16 of them kept the step time and slowdown restored from the checkpoint. 1 restore(s) found a checkpoint saved before the first estimate, so there was nothing to keep.

## 2. Point 4: DCP at 86 steps, one failure per 60 minutes

| Policy | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| DCP every 86 steps (new, main row) | 296 | 35 | 888 | 406 |
| DCP every 64 steps (Week 13, Week 12 setting) | 442 | 188 | 935 | 522 |
| Failure-aware (Week 13) | 165 | 50 | 346 | 187 |
| CheckFreq 1% (Week 13) | 137 | 51 | 356 | 181 |
| Kills in the run | 1 | 0 | 3 | |

| DCP run | Interval (s) | Waiting for the previous write (s per run) | Write (s, mean) | Saving (stall + slowdown, s) | Redone (s) |
|---|---|---|---|---|---|
| Seed 1, 64 steps | 278 | 288 | 279 | 362 | 497 |
| Seed 1, 86 steps | 388 | 0 | 312 | 68 | 499 |
| Seed 2, 64 steps | 279 | 297 | 279 | 376 | 0 |
| Seed 2, 86 steps | 382 | 0 | 306 | 80 | 0 |
| Seed 3, 64 steps | 283 | 221 | 284 | 234 | 1421 |
| Seed 3, 86 steps | 382 | 0 | 312 | 75 | 1515 |

- DCP every 86 steps minus DCP every 64 steps: -116 [-263, +32] (n = 3)
- DCP every 86 steps minus Failure-aware: +219 [-500, +938] (n = 3)

## 3. Redone work: plain and restart-aware model on the new runs

Inputs are the pooled Week 13 inputs (two-phase write 59 s, DCP write 293 s), fixed before these runs. Each run's own measured interval and kills. Seconds, summed over seeds.

| Run | Kills | Measured | Plain model | Restart-aware model |
|---|---|---|---|---|
| Failure-aware, no slowdown term | 24 | 1777 | 2294 (+29%) | 1729 (-3%) |
| Failure-aware, restore guard | 24 | 1773 | 2297 (+30%) | 1732 (-2%) |
| DCP every 86 steps | 4 | 2014 | 1938 (-4%) | 1938 (-4%) |
| Two-phase runs together | | 3550 | 4591 (+29%) | 3461 (-3%) |

## Checks

- Accounting residual: largest 17.9 s.
- Kills before the first step: 0.
- Redone steps that reproduced their logged loss: 1206 of 1206.
