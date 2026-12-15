# Analyses added in answer to the paperreview.ai review

Post hoc: written on 15 December 2026 after the review, on the Week 13 runs already made. Two-phase inputs pooled over those runs: stall 0.74 s, write 59 s, restart 90 s.

## 1. Redone work per run and per seed (restart-aware model, trace cap)

Error = model / measured - 1. Per seed: the three two-phase runs of a seed summed, then the mean over seeds with a 95% t interval. Per run: runs with at least one kill.

| Rate | Sum over all failures | Per seed, mean [95% interval] | Per run: median of absolute error | Per run: largest | Runs |
|---|---|---|---|---|---|
| 15 min | -3% | -1% [-10%, +7%] (n = 5) | 6% | -18% | 15 |
| 60 min | -2% | -2% [-12%, +8%] (n = 4) | 7% | +43% | 12 |

## 2. Wall-clock redone time against redone steps

Redone time is wall-clock: from the end of the restored step to the kill. Redone steps times the clean step time is the same work in clean-step-equivalent seconds. The difference is the stalls, slower steps and the unfinished step inside the redone window.

| Rate | Redone steps | Steps x clean step (s) | Wall-clock redone (s) | Wall-clock is larger by |
|---|---|---|---|---|
| 15 min | 1917 | 8273 | 8856 | 7% |
| 60 min | 719 | 3117 | 3263 | 5% |

## 3. Exact renewal form of the lost fraction

For the modelled process (Poisson kills in wall-clock time, restart R, a save every T, durable tau after the stall), the kept training per kill is (T - s) e^{-(R + tau + T)/M} / (1 - e^{-T/M}), so L_exact(T) = 1 - (T - s) e^{-(R + tau + T)/M} / (M (1 - e^{-T/M})). It counts the time to the first durable checkpoint after a restart, kills during a restart, and repeated kills. It does not model the slower first save of a process or a write time that changes with the interval.

| Rate | Interval (s) | Eq. 1 (s/h) | Exact (s/h) | Simulation, 200,000 kills (s/h) | Measured, mean of 15 two-phase runs (s/h) |
|---|---|---|---|---|---|
| 15 min | 75 | 780 | 703 | 701 | 686 |
| 60 min | 76 | 222 | 215 | 215 | 282 |

The measured means use the kills each seed drew (7.6 per run at 15 minutes against 8 expected; 2.2 at 60 minutes against 2 expected), so they are not an exact test of an expectation.

## 4. Does the regime map change under the exact form?

Write floor 71 s; CheckFreq 1% interval 74 s. Best interval and gain over CheckFreq 1% under Eq. 1 and under the exact form.

| Failure every | Best interval, Eq. 1 (s) | Best interval, exact (s) | Gain over CheckFreq 1%, Eq. 1 | Gain, exact |
|---|---|---|---|---|
| 0.25 h | 71 | 71 | 0% | 0% |
| 1 h | 73 | 73 | 0% | 0% |
| 2 h | 103 | 103 | 2% | 2% |
| 4 h | 146 | 146 | 11% | 11% |
| 6 h | 178 | 179 | 19% | 19% |
| 24 h | 357 | 357 | 52% | 52% |
| 168 h | 944 | 944 | 82% | 82% |

- The point where the best interval leaves the floor differs between the two forms by 0.3 minutes, and the point where the gain reaches 10% by 0.01 h. The regime map is the same under both.
