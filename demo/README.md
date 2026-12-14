# Three-minute live demo

One command, one terminal, about 1 minute 55 seconds on the laptop (RTX 3050 Laptop GPU, 4 GB).

    cd failure-aware-checkpoint
    bash demo/run_demo.sh              # the demo
    bash demo/run_demo.sh --quick      # rehearsal: tiny model on the CPU, about 30 seconds
    bash demo/run_demo.sh --dry-run    # print what it would run

The script uses `.venv` if it exists (`python3 -m venv .venv`, then `pip install -e ".[train]"`). The first run downloads and tokenises the training text once (about 15 seconds, needs the network); after that the demo runs offline. Do this before the presentation.

## What the demo does and why

A training job saves its state (a checkpoint) so it can restart after a crash. After a crash, the work done since the newest finished checkpoint is lost and must be redone. The project's claim is that this redone work can be predicted by a simple cost model, and that choosing the interval from the failure rate loses less time than CheckFreq, which chooses it from an overhead budget.

The demo trains GPT-2 small (124 million parameters) on the laptop GPU, twice, with the same two kills at 20 and 40 seconds:

1. Failure-aware policy (this project), told that failures come about every 30 seconds.
2. CheckFreq with a 1% overhead budget, the baseline, placed next to it.

The runs go one after the other, not in parallel. GPT-2 small with its optimizer state fills about 2.5 GB, so two would not fit in 4 GB. Running both on the same kill times is also what makes the comparison fair. Each run is 55 seconds, so the pair fits in the time limit.

## What the audience sees, and what to say

Lines below are the live output. Times are in seconds since the run began.

**Header (first 5 seconds).** It names the model, the kill times and the failure rate given to the rule. Say: "Same model, same two crashes for both methods. I kill the process with SIGKILL, so it gets no chance to clean up."

**START and first checkpoint (0 to 10 s).** The line `first checkpoint finished: write time tau` and the line after it show the measured stall s (the time training pauses to copy the state to host memory, about 0.23 s), the background write time tau (about 2 to 3 s) and the interval the rule chose (every 16 to 20 steps, about 4 to 5 s, for failure-aware; about 100 to 160 steps, 24 to 38 s, for CheckFreq). Say: "The library measures these itself. The failure-aware rule picks a short interval because failures are frequent. CheckFreq looks only at the 1% budget and picks a long one."

**KILL at 20 s.** Say: "The process is gone." Then **RESTART**: the job restores the newest finished checkpoint and prints its step. Say: "Failure-aware goes back to a checkpoint a few seconds old; CheckFreq has to go back to step 20, the first checkpoint, because its next one is 24 to 38 seconds away."

**Restore check.** The line `step N: recomputed loss X, logged before the kill X, difference 0.0` shows the first step computed again after the restore giving the same loss as before the kill. The summary line after each run counts all steps computed twice. Say: "The restored state is correct: the first step after the restore gives the loss logged before the crash." The first step after a restore matched to 2e-5 or better in every laptop run, usually exactly. Later redone steps drift by up to about 1e-3: some GPU kernels do not add numbers in a fixed order, so this is rounding, not a restore error. The cloud runs used the same 1e-3 tolerance.

**Result table (the end of the run; in the backup video it stays up for 18 seconds).** Read it top to bottom.
- `checkpoint every`: the interval each method used.
- `redone work, plain model`: measured work redone after the kills against the model's prediction `tau + T/2` per failure.
- `redone, restart-aware`: the same with the cap `min(u, tau + T/2)`, where u is the time since the last restart (a checkpoint cannot be older than the restart).
- `saving`, `restart`: the stall and slowdown paid for saves, and the time from the kill to the first new step (mostly Python start-up and loading).
- `TOTAL LOST`: the sum, in seconds of GPU time, measured against the model.

Say: "This is one run of each, with two kills, so it shows the mechanism, not which rule is better; on GPT-2 large over five seeds the two rules were not separable. Watch the redone-work row: the model predicts it from the age of the newest finished checkpoint."

Be honest about the last point. Two kills are a very small sample: the average-age formula is exact only over many failures, and CheckFreq's checkpoints are 24 seconds apart, so which moment the kill hits matters a lot. In five laptop runs the failure-aware prediction of redone work missed by 5 to 26% and the CheckFreq prediction was 50 to 85% too high. If asked why: with a 36-second interval, one kill can land anywhere from 2 to 38 seconds after the last finished checkpoint, and the model gives only the average. The paper's hours-long runs are the evidence for the "few percent" claim; the demo shows the mechanism. The model inputs are also measured on the same short run, so the table is a fit check, not a forecast.

## Numbers from the laptop

In five full runs the whole demo took 110 to 113 seconds; failure-aware lost 24 to 34 seconds and CheckFreq 34 to 36 seconds (one run each per demo, so no ranking). See `sample_output.txt` for one complete run.

## If it fails

- **No GPU or out of memory** (another program holds the GPU): run `bash demo/run_demo.sh --quick`. It uses a tiny model on the CPU, same story, about 30 seconds. The numbers are tiny (restart dominates).
- **Training data missing and no network**: use `--quick`, or show `demo/sample_output.txt`.
- **A run hangs**: press Ctrl-C, then `pkill -f train_gpt2.py`, then rerun.
- **Last resort**: show `demo/sample_output.txt`, which is the terminal output of a real run.

## Files

| File | What it is |
|---|---|
| `run_demo.sh` | The one command. Runs both policies under the supervisor, then the table. |
| `demo_report.py` | Reads the run records. `live` narrates one run; `table` prints the comparison of measured and predicted lost time. |
| `sample_output.txt` | Terminal output of one real run. |
| `run/`, `data/` | Created by the demo (records, cached tokens); ignored by git. |

All code is written for this project; the model is GPT-2 small with random initial weights and the text is WikiText-2.
