# Efficiency table: what each policy costs, p50 and p95

Week 13 records, GPT-2 large on one T4, five seeds, both failure rates pooled.
Times in seconds; lower is better. Memory is the peak over the run (GB), then the largest of the per-run peaks. n is the number of samples behind each percentile.

| Policy | Runs | Step, no write in flight p50 / p95 | Step, write in flight p50 / p95 | Stall per save p50 / p95 (n) | Wait for previous write p50 / p95 | Write p50 / p95 (n) | Restart per kill p50 / p95 (n) | Peak host memory | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|---|
| CheckFreq 1% | 10 | 4.18 / 4.78 | 4.18 / 4.78 | 0.74 / 0.74 (861) | 0.00 / 0.00 | 58.34 / 60.34 (823) | 93.41 / 124.36 (49) | 13.0 | 13.9 |
| CheckFreq 5% | 10 | 4.18 / 4.78 | 4.19 / 4.78 | 0.74 / 0.74 (895) | 0.00 / 0.00 | 58.40 / 60.43 (850) | 93.61 / 123.57 (49) | 11.7 | 13.9 |
| Failure-aware | 10 | 4.18 / 4.75 | 4.18 / 4.76 | 0.74 / 0.75 (857) | 0.00 / 0.00 | 58.41 / 60.33 (819) | 93.38 / 127.29 (49) | 12.9 | 13.9 |
| DCP every 64 steps | 10 | 4.19 / 4.78 | 4.44 / 4.71 | 3.40 / 9.32 (210) | 11.45 / 14.06 | 285.71 / 319.72 (169) | 30.51 / 75.70 (49) | 18.0 | 13.9 |

Stall is the copy to host memory alone; the wait for the previous write is its own column. Restart runs from the kill to the start of the first training step after the restore (process start, model build, reading the checkpoint).
