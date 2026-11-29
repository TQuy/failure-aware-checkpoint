## 1. Failure-aware interval decisions without the slowdown term

- Decisions recomputed: 884; changed: 146 (17%).
- Mean interval: 17.7 steps as run, 17.0 without the slowdown term.
- Longest interval: 56 as run, 19 without.
- Decisions at least 5 steps longer because of the slowdown term: 36; their slowdown estimates: 0.8% to 15.0%.

## 2. Saving cost: model with and without the slowdown term (seconds, summed over seeds)

Measured saving = stall + slowdown, minus waiting for the previous write. Inputs pooled over all two-phase runs.

Pooled: stall 0.74 s, write 59 s, slowdown 0.8%; C = 0.74 s without the term, 1.20 s with it.

| Rate | Policy | Model, no slowdown term | Model, with it | Measured | Slowdown part of measured |
|---|---|---|---|---|---|
| 15 min | CheckFreq 1% | 346 (-23%) | 565 (+25%) | 451 | 198 |
| 15 min | CheckFreq 5% | 359 (-30%) | 586 (+14%) | 513 | 244 |
| 15 min | Failure-aware | 354 (-40%) | 576 (-3%) | 593 | 328 |
| 60 min | CheckFreq 1% | 346 (-39%) | 563 (+0%) | 562 | 223 |
| 60 min | CheckFreq 5% | 358 (-29%) | 583 (+16%) | 501 | 151 |
| 60 min | Failure-aware | 337 (-31%) | 549 (+12%) | 489 | 157 |

## 3. Rare failures: intervals and predicted gain (pooled Week 13 costs)

Step 4.30 s, restart 90 s per kill. CheckFreq ignores the failure rate, so its interval is the same at every rate.

| Failure every | Slowdown term | CheckFreq 1% / 5% (steps) | Failure-aware (steps) | Lost s/h, CheckFreq 1% | Lost s/h, failure-aware | Predicted gain |
|---|---|---|---|---|---|---|
| 0.25 h | yes | 18 / 17 | 17 | 805 | 800 | 0.7% |
| 0.25 h | no | 18 / 17 | 17 | 783 | 777 | 0.8% |
| 1 h | yes | 18 / 17 | 22 | 243 | 242 | 0.6% |
| 1 h | no | 18 / 17 | 17 | 222 | 221 | 0.1% |
| 6 h | yes | 18 / 17 | 53 | 87 | 63 | 28.0% |
| 6 h | no | 18 / 17 | 42 | 65 | 54 | 16.8% |
| 24 h | yes | 18 / 17 | 106 | 64 | 25 | 60.5% |
| 24 h | no | 18 / 17 | 83 | 42 | 21 | 50.0% |

The gain at 6 and 24 hours comes from the saving term: the failure-aware rule saves less often. A kill-free run at each interval measures that saving cost directly; the redone-work term was checked by the kills at 15 and 60 minutes.
