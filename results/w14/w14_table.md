# Week 14 update: runs of 1 December 2026

GPT-2 large and GPT-2 small on one NVIDIA T4, checkpoints over NFS to the storage machine, 1-hour runs, one boot.

## 1. GPT-2 large without kills: saving cost per hour

Model inputs (Week 13, fixed in advance): stall 0.74 s, write 59 s, slowdown 0.8%; C = 1.20 s with the slowdown term, 0.74 s without.
Same inputs measured on these six runs: stall 0.73 s, write 60 s, slowdown 0.0%, C = 0.75 s.

Measured = stall + slowdown − waiting, per hour. Slowdown keeps its sign (steps faster than the clean mean count as negative). The steady column also removes the first save's extra stall (about 4 s, paid once per process, not per hour); the model describes the steady state.

| Interval (steps) | Saves | Time between saves (s) | Slowdown, signed / clipped (s) | Measured (s/h) | Measured, steady (s/h) | Model with term (s/h) | Model without term (s/h) |
|---|---|---|---|---|---|---|---|
| 17 | 49 | 72 | -0.9 / 6.0 | 39.5 | 35.2 | 60.3 (+71%) | 37.0 (+5%) |
| 42 | 19 | 176 | +0.6 / 2.6 | 19.7 | 15.4 | 24.5 (+59%) | 15.1 (-2%) |
| 53 | 15 | 222 | +0.4 / 2.0 | 16.8 | 12.2 | 19.5 (+59%) | 11.9 (-2%) |
| 83 | 10 | 348 | +0.2 / 1.2 | 11.7 | 7.6 | 12.4 (+63%) | 7.6 (+0%) |
| 106 | 7 | 444 | +0.2 / 0.8 | 10.2 | 6.0 | 9.7 (+62%) | 6.0 (-1%) |
| 17, repeat | 48 | 72 | +0.3 / 5.9 | 40.4 | 36.4 | 60.2 (+66%) | 36.9 (+2%) |

The percentages compare the model with the steady measurement.

## 2. Rare failures: lost time per hour with the saving part measured

Failure part from the model: lam (tau + T/2 + R), tau = 59 s, R = 90 s (Week 13). The saving part is the steady measurement of section 1. CheckFreq's 17 steps is the mean of the two 17-step runs.

| Failure every | Slowdown term | Failure-aware (steps) | CheckFreq 1% (s/h) | Failure-aware (s/h) | Gain, measured saving | Gain, model only (same term) |
|---|---|---|---|---|---|---|
| 6 h | yes | 53 | 67 | 56 | 17% | 31% |
| 6 h | no | 42 | 67 | 55 | 18% | 19% |
| 24 h | yes | 106 | 43 | 21 | 51% | 63% |
| 24 h | no | 83 | 43 | 21 | 52% | 53% |

The model-only gain here uses each run's measured interval, so it can differ by a point or two from the Week 13 ablation, which used whole-step intervals.

## 3. GPT-2 small at one failure per 15 minutes (one seed, shared kill times)

Inputs measured on these three runs: step 2.72 s, stall 0.13 s, write 14.1 s, slowdown -0.1%, C = 0.12 s, restart 20 s per kill.

| Policy | Kills | Interval (steps) | Lost s/h | Saving: model / measured | Redone: model / measured | Redone, restart-aware | Restart: model / measured | Total: model / measured |
|---|---|---|---|---|---|---|---|---|
| CheckFreq 1% | 4 | 6–8 | 186 | 22 / 22 | 95 / 76 (+25%) | 95 (+25%) | 81 / 79 | 199 / 186 (+7%) |
| CheckFreq 5% | 4 | 7–7 | 204 | 22 / 21 | 95 / 94 (+1%) | 95 (+1%) | 81 / 80 | 199 / 204 (-3%) |
| Failure-aware | 4 | 7–11 | 212 | 22 / 22 | 95 / 104 (-8%) | 95 (-8%) | 81 / 85 | 199 / 212 (-6%) |

## 4. The Week 13 saving-cost ablation, remeasured (seconds, summed over five seeds)

`w13_ablation.md` compared the model with the accounting's clipped slowdown and counted the first save of every life (each restore starts a new life with a long first stall). Here the slowdown keeps its sign and the steady column removes the first saves' extra stall.

| Rate | Policy | Measured, clipped | Measured, signed | Measured, steady | Model without term | Model with term |
|---|---|---|---|---|---|---|
| 15 min | CheckFreq 1% | 451 | 421 | 394 | 346 (-12%) | 565 (+43%) |
| 15 min | CheckFreq 5% | 513 | 482 | 457 | 359 (-21%) | 586 (+28%) |
| 15 min | Failure-aware | 593 | 592 | 565 | 354 (-37%) | 576 (+2%) |
| 60 min | CheckFreq 1% | 562 | 461 | 438 | 346 (-21%) | 563 (+28%) |
| 60 min | CheckFreq 5% | 501 | 462 | 440 | 358 (-19%) | 583 (+32%) |
| 60 min | Failure-aware | 489 | 447 | 426 | 337 (-21%) | 549 (+29%) |

## Checks

- Accounting residual (lost minus its parts): large fixed-17 -3.7 s, large fixed-42 +10.6 s, large fixed-53 +15.7 s, large fixed-83 +2.1 s, large fixed-106 +17.7 s, large fixed-17-r2 +2.2 s, small cf1 +3.6 s, small cf5 +3.2 s, small fa -4.4 s.
  In the kill-free runs it is the end of the run: the 1-hour limit stops training while a background write is in flight, and the process waits for that write before it exits. It is not part of the saving cost per hour.
- Step-time drift over the boot: the two 17-step runs at the start and end have clean steps of 4.177 and 4.182 s (+0.1%).
- Kills before the first step: 0.
