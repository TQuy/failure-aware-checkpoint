#!/usr/bin/env bash
# Positive control on one local GPU: GPT-2 small, one failure per 3 minutes on average,
# where the cost model predicts the failure-aware rule beats CheckFreq 1% by about 26%.
#
# Per seed: a 5-minute reference run (no checkpoints, no kills), then failure-aware,
# CheckFreq 1% and CheckFreq 5% for 20 minutes each on the same seeded kill times,
# in an order that rotates by seed.
#
#   bash experiments/run-positive-control.sh                 seeds 1-5
#   SEEDS="1" DURATION=120 REF=30 bash experiments/run-positive-control.sh   smoke test
#
# Stops itself after MAX_HOURS (default 7). Results in results/pc/seedN/<policy>/.
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore

SEEDS=${SEEDS:-"1 2 3 4 5"}
MTBF=${MTBF:-180}
DURATION=${DURATION:-1200}
REF=${REF:-300}
MAX_HOURS=${MAX_HOURS:-7}
OUT=${OUT:-$ROOT/results/pc}
CKPT=${CKPT:-$ROOT/.pc-ckpt}
MODEL="--model gpt2 --batch 2 --seq 256 --grad-ckpt"
DEADLINE=$(( $(date +%s) + MAX_HOURS * 3600 ))

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/progress.log"; }

run_cell() {  # seed policy name duration mtbf
  local seed=$1 policy=$2 name=$3 dur=$4 mtbf=$5 dir="$OUT/seed$1/$3"
  if [ -f "$dir/accounting.json" ]; then log "seed $seed $name: done before, skipped"; return 0; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then log "deadline reached, stopping"; exit 0; fi
  rm -rf "$dir" "$CKPT"; mkdir -p "$dir"
  log "seed $seed $name: start ($dur s)"
  python -m facp.supervisor --duration "$dur" --mtbf "$mtbf" --seed "$seed" --record "$dir/supervisor.jsonl" -- \
    python examples/train_gpt2.py $MODEL --policy "$policy" --seed 0 --ckpt-dir "$CKPT" \
      --record "$dir/train.jsonl" --data-dir "$ROOT/demo/data" > "$dir/stdout.log" 2>&1
  local clean=""
  if [ "$name" != ref ] && [ -f "$OUT/seed$seed/ref/accounting.json" ]; then
    clean=$(python -c "import json;print(json.load(open('$OUT/seed$seed/ref/accounting.json'))['clean_step_s'])")
  fi
  python -m facp.accounting "$dir" ${clean:+--clean-step $clean} > "$dir/accounting.json.tmp" 2> "$dir/accounting.err" \
    && mv "$dir/accounting.json.tmp" "$dir/accounting.json"
  rm -rf "$CKPT"
  log "seed $seed $name: end, $(python -c "import json;a=json.load(open('$dir/accounting.json'));print(f\"kills {a['kills']} lost {a['lost_s_per_hour']:.0f} s/h\")" 2>/dev/null || echo 'accounting failed')"
}

mkdir -p "$OUT"
{ echo "MTBF=$MTBF DURATION=$DURATION REF=$REF SEEDS=$SEEDS MODEL=$MODEL";
  python -c "import torch;print('torch', torch.__version__, torch.cuda.get_device_name(0))"; } > "$OUT/settings.txt"
log "start: seeds $SEEDS, deadline $(date -d @$DEADLINE '+%F %T')"
for seed in $SEEDS; do
  run_cell "$seed" none ref "$REF" 0
  case $(( seed % 3 )) in
    1) order="fa cf1 cf5" ;;
    2) order="cf1 cf5 fa" ;;
    0) order="cf5 fa cf1" ;;
  esac
  for p in $order; do
    case $p in
      fa)  run_cell "$seed" "failure-aware:$MTBF" fa  "$DURATION" "$MTBF" ;;
      cf1) run_cell "$seed" checkfreq:0.01       cf1 "$DURATION" "$MTBF" ;;
      cf5) run_cell "$seed" checkfreq:0.05       cf5 "$DURATION" "$MTBF" ;;
    esac
  done
done
log "all seeds finished"
