#!/usr/bin/env bash
# Three-minute live demo: failure-aware checkpointing against CheckFreq 1%,
# GPT-2 small, kills with SIGKILL at fixed times, restore check, final table.
#
#   bash demo/run_demo.sh            full demo (about 2.5 minutes on the laptop GPU)
#   bash demo/run_demo.sh --quick    about 40 seconds, tiny model on CPU, for a rehearsal
#   bash demo/run_demo.sh --dry-run  print the commands and stop
#
# Environment overrides: DEMO_DURATION (seconds per run), DEMO_KILLS (kill times),
# DEMO_OUT (output folder, default demo/run).
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD

MODE=full
for a in "$@"; do
  case "$a" in
    --quick) MODE=quick ;;
    --dry-run) MODE=dry ;;
    -h|--help) sed -n 2,11p "$0"; exit 0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
OUT=${DEMO_OUT:-$ROOT/demo/run}

# The two runs go one after the other: GPT-2 small plus its optimizer state
# fills about 2.5 GB, and the laptop GPU has 4 GB.
if [ "$MODE" = quick ]; then
  MODEL="--model tiny --device cpu --batch 4 --seq 128"
  DURATION=${DEMO_DURATION:-14}
  KILLS=${DEMO_KILLS:-"6 11"}
else
  MODEL="--model gpt2 --batch 2 --seq 256 --grad-ckpt"
  DURATION=${DEMO_DURATION:-55}
  KILLS=${DEMO_KILLS:-"20 40"}
fi
MTBF=${DEMO_MTBF:-30}   # the failure rate the rule is told: one failure per MTBF seconds

run_one() {  # policy label dir
  local policy=$1 label=$2 dir=$3
  rm -rf "$dir"; mkdir -p "$dir"
  python -m facp.supervisor --duration "$DURATION" --record "$dir/supervisor.jsonl" --kill-at $KILLS -- \
    python examples/train_gpt2.py $MODEL --policy "$policy" --ckpt-dir "$dir/ckpt" \
      --record "$dir/train.jsonl" --data-dir "$ROOT/demo/data" > "$dir/stdout.log" 2>&1 &
  local sup=$!
  python demo/demo_report.py live "$dir" "$label"
  wait "$sup"
  python -m facp.accounting "$dir" > "$dir/accounting.json" 2>/dev/null || true
  rm -rf "$dir/ckpt"
}

echo "FAILURE-AWARE CHECKPOINTING: LIVE DEMO"
echo "Model: $MODEL"
echo "Each run lasts ${DURATION}s and is killed with SIGKILL at: $KILLS seconds."
echo "The failure-aware rule is told: one failure every ${MTBF}s."
echo

if [ "$MODE" = dry ]; then
  echo "[dry run] run 1: python -m facp.supervisor --duration $DURATION --kill-at $KILLS -- python examples/train_gpt2.py $MODEL --policy failure-aware:$MTBF ..."
  echo "[dry run] run 2: same, with --policy checkfreq:0.01"
  echo "[dry run] then: python demo/demo_report.py table $OUT/fa 'Failure-aware' $OUT/cf 'CheckFreq 1%'"
  exit 0
fi

# Tokenise the training text once, before the clock starts (needs the network only the first time).
if [ "$MODE" != quick ] && [ ! -f "$ROOT/demo/data/wikitext2_train_gpt2.pt" ]; then
  echo "Preparing training data (first time only)..."
  python -c "import sys; sys.path.insert(0,'examples'); from pathlib import Path; import train_gpt2; train_gpt2.load_tokens('gpt2', Path('$ROOT/demo/data'), 0)" >/dev/null 2>&1
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore

START=$(date +%s)
run_one "failure-aware:$MTBF" "RUN 1 of 2: FAILURE-AWARE (this project)" "$OUT/fa"
echo
run_one "checkfreq:0.01" "RUN 2 of 2: CHECKFREQ 1% (baseline)" "$OUT/cf"
python demo/demo_report.py table "$OUT/fa" "Failure-aware" "$OUT/cf" "CheckFreq 1%"
echo
echo "Wall clock: $(( $(date +%s) - START )) seconds."
