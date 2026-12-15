# Paper analyses: held-out test, waiting term, regime map

Week 13 runs found: 40 of 40. No new runs; everything below is computed from the existing records.

## 1. Held-out test: inputs from seeds 1-3, predictions for seeds 4-5

Inputs pooled over the 24 Week 13 runs of seeds 1-3, fixed before looking at seeds 4-5:

| Input | Two-phase | DCP |
|---|---|---|
| Stall per save, median (s) | 0.74 | 2.72 |
| Background write, mean (s) | 59 | 283 |
| Step slowdown while writing | 0.7% | -0.1% |
| Restart per kill R (s) | 85 | 41 |

Each run's own interval and kill times are given to the model; nothing else from seeds 4-5.

Seconds, summed over seeds 4 and 5. Saving excludes waiting; waiting is its own column.

| Rate | Policy | Kills | Saving, no slowdown term / with / measured | Waiting: model / measured | Redone: restart-aware / plain / measured | Restart: model / measured | Total: model / measured | Miss |
|---|---|---|---|---|---|---|---|---|
| 15 min | CheckFreq 1% | 14 | 137 / 212 / 170 | 0 / 50 | 1118 / 1361 / 1232 | 1192 / 1333 | 2448 / 2775 | -12% |
| 15 min | CheckFreq 5% | 14 | 145 / 224 / 190 | 0 / 45 | 1104 / 1332 / 1107 | 1192 / 1263 | 2441 / 2582 | -5% |
| 15 min | DCP every 64 steps | 14 | 128 / 110 / 12 | 76 / 302 | 4588 / 6104 / 4872 | 571 / 503 | 5364 / 5671 | -5% |
| 15 min | Failure-aware | 14 | 141 / 217 / 269 | 0 / 50 | 1117 / 1348 / 1195 | 1192 / 1319 | 2450 / 2830 | -13% |
| 60 min | CheckFreq 1% | 7 | 137 / 212 / 297 | 0 / 35 | 679 / 679 / 672 | 596 / 733 | 1413 / 1658 | -15% |
| 60 min | CheckFreq 5% | 7 | 143 / 221 / 225 | 0 / 38 | 670 / 670 / 756 | 596 / 726 | 1409 / 1733 | -19% |
| 60 min | DCP every 64 steps | 7 | 125 / 107 / 61 | 32 / 354 | 2773 / 3061 / 3341 | 286 / 315 | 3216 / 4060 | -21% |
| 60 min | Failure-aware | 7 | 130 / 201 / 232 | 0 / 26 | 700 / 700 / 674 | 596 / 730 | 1426 / 1657 | -14% |

All 16 held-out runs together: model 20166 s against measured 22966 s (-12%); with the plain redone term 22671 s (-1%).
By part, all 16 runs: save 1086 / 1455 (-25%); wait 108 / 899 (-88%); redone 12749 / 13850 (-8%); redone plain 15254 / 13850 (+10%); restart 6223 / 6922 (-10%).
Per run, the total misses by a median of 15% (largest 44%).

## 2. Waiting term (point 6)

Per save, the model waits E[max(0, tau - k s)] with tau drawn from the seed 1-3 write times. Seconds per 2-hour run.

| Run | Compute time between saves (s) | Saves | Waiting: model / measured |
|---|---|---|---|
| DCP 64 steps, seed 1, 15 min | 280 | 24 | 99 / 150 |
| DCP 64 steps, seed 1, 60 min | 263 | 26 | 522 / 288 |
| DCP 64 steps, seed 2, 15 min | 263 | 26 | 518 / 262 |
| DCP 64 steps, seed 2, 60 min | 264 | 26 | 508 / 297 |
| DCP 64 steps, seed 3, 15 min | 266 | 25 | 443 / 150 |
| DCP 64 steps, seed 3, 60 min | 266 | 25 | 426 / 221 |
| DCP 64 steps, seed 4, 15 min | 290 | 23 | 32 / 140 |
| DCP 64 steps, seed 4, 60 min | 291 | 23 | 31 / 142 |
| DCP 64 steps, seed 5, 15 min | 287 | 24 | 44 / 162 |
| DCP 64 steps, seed 5, 60 min | 305 | 22 | 2 / 212 |
| DCP 86 steps, seed 1, 60 min (Week 14b) | 385 | 19 | 0 / 0 |
| DCP 86 steps, seed 2, 60 min (Week 14b) | 379 | 19 | 0 / 0 |
| DCP 86 steps, seed 3, 60 min (Week 14b) | 376 | 19 | 0 / 0 |
| CheckFreq 1%, seed 4, 15 min | 77 | 93 | 0 / 30 |
| CheckFreq 1%, seed 4, 60 min | 75 | 93 | 0 / 19 |
| CheckFreq 1%, seed 5, 15 min | 76 | 93 | 0 / 20 |
| CheckFreq 1%, seed 5, 60 min | 77 | 93 | 0 / 16 |

Runs not used to draw the write times (seeds 4-5 and the 86-step runs): model 108 s against measured 655 s (-83%).

## 3. Regime map (point 2)

Measured two-phase costs, pooled over all 40 Week 13 runs: C = stall = 0.74 s (no slowdown term), write 59 s, restart 90 s.

Write floor: 1.2 x (stall + write) = 71 s. Young's optimum sqrt(2 C M) rises above the floor when M > floor^2 / (2 C) = 3433 s (57 minutes).

CheckFreq 1% saves every max(C / 0.01, floor) = 74 s; 5%: 71 s. A fixed budget b is optimal only where sqrt(2 C M) = C / b, that is M = C / (2 b^2): for 1% at C = 0.74 s, M = 1.0 h.

| Failure every | Failure-aware interval (s) | Predicted lost, CheckFreq 1% (s/h) | Failure-aware (s/h) | Gain over 1% | Gain over 5% |
|---|---|---|---|---|---|
| 0.25 h | 71 | 778 | 775 | 0% | 0% |
| 0.5 h | 71 | 407 | 406 | 0% | 0% |
| 1 h | 73 | 222 | 222 | 0% | 0% |
| 2 h | 103 | 129 | 126 | 2% | 3% |
| 6 h | 178 | 67 | 55 | 19% | 20% |
| 12 h | 252 | 51 | 33 | 35% | 37% |
| 24 h | 357 | 44 | 21 | 52% | 53% |
| 72 h | 618 | 39 | 11 | 72% | 73% |
| 168 h | 944 | 37 | 7 | 82% | 83% |

- Predicted gain over CheckFreq 1% first reaches 5% at one failure every 2.7 h.
- Predicted gain over CheckFreq 1% first reaches 10% at one failure every 3.9 h.
- Predicted gain over CheckFreq 5% first reaches 5% at one failure every 2.5 h.
- Predicted gain over CheckFreq 5% first reaches 10% at one failure every 3.6 h.

## 4. Sample-size limit of the Week 13 comparison

Paired differences over five seeds; detectable = (t_0.975 + t_0.80) x sd / sqrt(n), df = n - 1.

| Rate | Compared with | sd of paired difference (s/h) | Smallest detectable, n = 5 | Observed | Seeds needed for 5% |
|---|---|---|---|---|---|
| 15 min | CheckFreq 1% | 28 | 46 s/h (7%) | -2% | 8 |
| 15 min | CheckFreq 5% | 58 | 96 s/h (14%) | +1% | 26 |
| 60 min | CheckFreq 1% | 15 | 25 s/h (9%) | +1% | 12 |
| 60 min | CheckFreq 5% | 17 | 28 s/h (10%) | -5% | 13 |

## 5. Restart cap in closed form (added 15 December)

Two-phase Week 13 runs, all five seeds. Per kill, plain: a = tau + T/2; trace cap: min(u, a) with the measured time u since the resume; closed form: exp(-lam R) (1 - exp(-lam a)) / lam, which needs no kill times. tau = 59 s, R = 90 s. Seconds, summed over runs.

| Rate | Kills | Kills during a restart (measured / expected) | Measured | Plain | Trace cap | Closed form |
|---|---|---|---|---|---|---|
| 15 min | 114 | 20 / 10.9 | 8856 | 10952 (+24%) | 8560 (-3%) | 9397 (+6%) |
| 60 min | 33 | 0 / 0.8 | 3263 | 3204 (-2%) | 3204 (-2%) | 3083 (-6%) |

