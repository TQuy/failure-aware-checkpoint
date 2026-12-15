# Crossover test: GPT-2 small, one V100, one failure per 300 s

Seeds with all five cells: [1, 2, 3, 4, 5, 6]; failures per run: [4, 1, 7, 6, 3, 3] (total 24, expected 23.9). Lost time in seconds per training hour; lower is better.

## 1. Lost time per cell

| Cell | Interval (s) | Write (s) | Stall (s) | Restart per failure (s) | Lost s/h, mean | Eq. 1, before the runs | Exact form, before the runs |
|---|---|---|---|---|---|---|---|
| Fast write, 9 s | 10.2 | 4.8 | 0.127 | 11.8 | 472 | 310 | 297 |
| Fast write, 36 s | 39.6 | 4.8 | 0.127 | 11.6 | 517 | 434 | 411 |
| Fast write, 108 s | 117.9 | 4.8 | 0.127 | 10.9 | 756 | 857 | 778 |
| Slow write, 36 s | 39.7 | 24.9 | 0.127 | 11.6 | 657 | 674 | 616 |
| Slow write, 108 s | 118.8 | 25.0 | 0.127 | 11.0 | 1056 | 1097 | 960 |

## 2. Paired differences over seeds against the predictions

| Difference | Measured, mean [95% t interval] | Exact form | Eq. 1 | Mean / exact form | Verdict |
|---|---|---|---|---|---|
| Slow minus fast write, 36 s | +140 [+67, +213] | +205 | +240 | 0.68 | confirmed |
| Slow minus fast write, 108 s | +300 [-0, +600] | +182 | +240 | 1.65 | not separable from 0 |
| 108 s minus 9 s, fast write | +284 [-8, +576] | +481 | +547 | 0.59 | not separable from 0 |
| 108 s minus 36 s, slow write | +399 [+150, +648] | +344 | +423 | 1.16 | confirmed |
| 36 s minus 9 s, fast write | +45 [-69, +160] | +114 | +124 | 0.40 | not separable from 0 |

- Write-time effect: a miss by the rule fixed before the runs (1 of 2 differences pass).
- Interval effect: a miss by the rule fixed before the runs (1 of 2 differences pass).

## 3. The model per run, pilot inputs, each run's own interval and failure times

Seconds, summed over the seeds. Redone work uses the restart-aware cap.

| Cell | Failures | Saving: model / measured (stall + slowdown) | Redone: model / measured | Restart: model / measured | Total: model / measured | Miss |
|---|---|---|---|---|---|---|
| Fast write, 9 s | 24 | 89 / 386 (85 + 301) | 223 / 195 | 298 / 283 | 610 / 939 | -35% |
| Fast write, 36 s | 24 | 23 / 82 (21 + 62) | 521 / 581 | 298 / 279 | 842 / 1029 | -18% |
| Fast write, 108 s | 24 | 8 / 21 (7 + 14) | 1247 / 1124 | 298 / 261 | 1553 / 1504 | +3% |
| Slow write, 36 s | 24 | 23 / 177 (20 + 157) | 911 / 856 | 298 / 278 | 1232 / 1307 | -6% |
| Slow write, 108 s | 24 | 8 / 43 (6 + 37) | 1595 / 1697 | 298 / 264 | 1900 / 2101 | -10% |

## 4. Post hoc: the model with the inputs measured in these runs

Not a forecast. Stall, write and restart are those of section 1. The second pair of columns adds the slowdown of steps while a write is active to the cost per save (stall + slowdown x write), which the paper's cost per save leaves out.

| Cell | Slowdown while writing | Eq. 1 / exact, cost = stall | Eq. 1 / exact, cost = stall + slowdown | Measured |
|---|---|---|---|---|
| Fast write, 9 s | +7% | 305 / 293 | 423 / 403 | 472 |
| Fast write, 36 s | +8% | 446 / 422 | 480 / 452 | 517 |
| Fast write, 108 s | +7% | 899 / 814 | 910 / 822 | 756 |
| Slow write, 36 s | +2% | 688 / 628 | 724 / 658 | 657 |
| Slow write, 108 s | +2% | 1149 / 1001 | 1164 / 1012 | 1056 |

## 5. Numbers quoted in the paper

- Redone work, restart-aware model with pilot inputs against measured, per cell: f9 +14%, f36 -10%, f108 +11%, s36 +6%, s108 -6%; all cells together 4497 / 4453 s (+1%).
- Fast-write runs, all steps pooled: 83.0 ms per step with no write active, 89.3 ms while a write is active (+7.6%). Cost per save with the slowdown: 0.127 + 0.076 x 4.8 = 0.49 s; Young's interval is then 17.2 s (with the stall alone: 8.7 s).
- f9: predicted before the runs (exact form) -37% from measured; post hoc exact form with slowdown -15%.
- f36: predicted before the runs (exact form) -21% from measured; post hoc exact form with slowdown -13%.
- f108: predicted before the runs (exact form) +3% from measured; post hoc exact form with slowdown +9%.
- s36: predicted before the runs (exact form) -6% from measured; post hoc exact form with slowdown +0%.
- s108: predicted before the runs (exact form) -9% from measured; post hoc exact form with slowdown -4%.

Per run (lost s/h): seed 1 (4 failures): f9 418, f36 492, f108 1042, s36 596, s108 1038; seed 2 (1 failures): f9 418, f36 368, f108 356, s36 493, s108 731; seed 3 (7 failures): f9 573, f36 740, f108 1180, s36 958, s108 1503; seed 4 (6 failures): f9 603, f36 721, f108 846, s36 762, s108 850; seed 5 (3 failures): f9 280, f36 363, f108 483, s36 494, s108 1254; seed 6 (3 failures): f9 540, f36 417, f108 628, s36 639, s108 959
