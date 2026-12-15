# Positive control: GPT-2 small, one local GPU, one failure per 3 minutes

Seeds with all three policies: [1, 2, 3, 4, 5]. Lost time in seconds per hour; lower is better.

## 1. Lost time and paired differences

| Policy | Mean interval (s) | Kills per run | Lost s/h, mean | Predicted before the runs |
|---|---|---|---|---|
| Failure-aware | 9.4 | 6.4 | 354 | 468 |
| CheckFreq 1% | 23.0 | 6.4 | 443 | 633 |
| CheckFreq 5% | 6.1 | 6.4 | 510 | 493 |

| Paired difference (positive = failure-aware lost less) | Measured, mean [95% t interval] | Predicted |
|---|---|---|
| CheckFreq 1% - failure-aware | +89 [-20, +198] (n = 5, not separable) s/h; +20% of CheckFreq 1%'s mean loss (mean of per-seed percentages +15%) | +165 s/h (+26%) |
| CheckFreq 5% - failure-aware | +156 [+109, +204] (n = 5) s/h; +31% of CheckFreq 5%'s mean loss (mean of per-seed percentages +31%) | +25 s/h (+5%) |

## 2. The model per part, pilot inputs fixed before the runs

Seconds, summed over the complete seeds. Each run gives the model its own interval and kill times.

| Policy | Kills | Saving: model / measured | Redone: restart-aware / plain / measured | Restart: model / measured | Total: model / measured | Miss |
|---|---|---|---|---|---|---|
| Failure-aware | 32 | 226 / 137 | 211 / 224 / 220 | 314 / 219 | 751 / 588 | +28% |
| CheckFreq 1% | 32 | 92 / 50 | 396 / 441 / 460 | 314 / 218 | 802 / 736 | +9% |
| CheckFreq 5% | 32 | 350 / 327 | 163 / 170 / 231 | 314 / 237 | 827 / 849 | -3% |

Redone miss per policy (restart-aware): Failure-aware -4%; CheckFreq 1% -14%; CheckFreq 5% -29%

## 3. Post hoc: the model with the inputs measured in these runs

Not a forecast: the inputs below were measured in the runs themselves. Stall is the median, write the mean, restart the mean per kill, pooled over each policy's runs; the interval is the one each policy used. L(T) = 3600 (s/T + (tau + T/2 + R)/M), M = 180 s.

| Policy | Stall (s) | Write (s) | Restart per kill (s) | Interval (s) | Model s/h | Measured s/h | Miss |
|---|---|---|---|---|---|---|---|
| Failure-aware | 0.231 | 1.61 | 6.9 | 9.4 | 352 | 354 | -1% |
| CheckFreq 1% | 0.232 | 1.58 | 6.8 | 23.0 | 434 | 443 | -2% |
| CheckFreq 5% | 0.232 | 4.12 | 7.4 | 6.1 | 428 | 510 | -16% |

CheckFreq 1% - failure-aware: model with measured inputs +82 s/h, measured +89 s/h.
Spread of the per-seed difference: sd 88 s/h; separating a difference of this size at 80% power needs about 8 seeds (normal approximation).

Per run (lost s/h): seed 1: fa 363, cf1 537, cf5 583; seed 2: fa 257, cf1 202, cf5 373; seed 3: fa 485, cf1 590, cf5 631; seed 4: fa 441, cf1 582, cf5 588; seed 5: fa 225, cf1 304, cf5 377
