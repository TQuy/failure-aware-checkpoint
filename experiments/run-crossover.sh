#!/usr/bin/env bash
# Crossover test asked for by the paperreview.ai review: one workload and one checkpointer,
# two write times (native, and native plus an injected delay), fixed intervals on both sides
# of the predicted best one, the same seeded kill times for every cell of a seed.
#
# One stream per GPU; each stream runs its seeds one after another:
#   GPU=0 SEEDS="1 4" bash experiments/run-crossover.sh
#   GPU=2 SEEDS=9 DURATION=90 REF=30 CELLS="f9 s36" OUT=/tmp/xsmoke bash experiments/run-crossover.sh   (smoke test)
#
# Cells: f = fast (native) write, s = slow write (+DELAY seconds); the number is the interval in seconds.
# Per seed: a reference run without checkpoints or kills, then the cells in an order that rotates by seed.
# Stops itself after MAX_HOURS. Results in $OUT/seedN/<cell>/.
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
. .venv/bin/activate
GPU=${GPU:?set GPU}
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore
SEEDS=${SEEDS:?set SEEDS}
MTBF=${MTBF:-300}
DURATION=${DURATION:-1200}
REF=${REF:-180}
DELAY=${DELAY:-20}
MAX_HOURS=${MAX_HOURS:-4.5}
OUT=${OUT:-$ROOT/results/xover}
DATA=${DATA:-$ROOT/../data}
CKPT=${CKPT:-$ROOT/../ckpt-gpu$GPU}
CELLS=${CELLS:-"f9 s36 f108 f36 s108"}
MODEL="--model gpt2 --batch 2 --seq 256 --grad-ckpt"
declare -A STEPS=( [9]=116 [36]=470 [108]=1414 )   # (interval - 0.127 s stall) / 0.0763 s step, from the pilot
DEADLINE=$(python -c "import time;print(int(time.time()+$MAX_HOURS*3600))")
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] gpu $GPU: $*" | tee -a "$OUT/progress-gpu$GPU.log"; }

gpu_free() {  # true if nothing else holds memory on this GPU
  local used; used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -lt 200 ]
}

run_cell() {  # seed cell duration
  local seed=$1 cell=$2 dur=$3 dir="$OUT/seed$1/$2" policy=none delay=0 mtbf=$MTBF
  if [ -f "$dir/accounting.json" ]; then log "seed $seed $cell: done before, skipped"; return 0; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then log "deadline reached, stopping"; exit 0; fi
  if ! gpu_free; then log "GPU $GPU is in use by someone else, stopping this stream"; exit 0; fi
  if [ "$cell" = ref ]; then mtbf=0; else
    policy="fixed:${STEPS[${cell:1}]}"
    [ "${cell:0:1}" = s ] && delay=$DELAY
  fi
  rm -rf "$dir" "$CKPT"; mkdir -p "$dir"
  log "seed $seed $cell: start ($dur s, policy $policy, write delay $delay s)"
  FACP_WRITE_DELAY=$delay python -m facp.supervisor --duration "$dur" --mtbf "$mtbf" --seed "$seed" \
    --record "$dir/supervisor.jsonl" -- \
    python examples/train_gpt2.py $MODEL --policy "$policy" --seed 0 --ckpt-dir "$CKPT" \
      --record "$dir/train.jsonl" --data-dir "$DATA" > "$dir/stdout.log" 2>&1
  local clean=""
  if [ "$cell" != ref ] && [ -f "$OUT/seed$seed/ref/accounting.json" ]; then
    clean=$(python -c "import json;print(json.load(open('$OUT/seed$seed/ref/accounting.json'))['clean_step_s'])")
  fi
  python -m facp.accounting "$dir" ${clean:+--clean-step $clean} > "$dir/accounting.json.tmp" 2> "$dir/accounting.err" \
    && mv "$dir/accounting.json.tmp" "$dir/accounting.json"
  rm -rf "$CKPT"
  log "seed $seed $cell: end, $(python -c "import json;a=json.load(open('$dir/accounting.json'));print(f\"kills {a['kills']} lost {a['lost_s_per_hour']:.0f} s/h\")" 2>/dev/null || echo 'accounting failed')"
}

{ echo "GPU=$GPU SEEDS=$SEEDS MTBF=$MTBF DURATION=$DURATION REF=$REF DELAY=$DELAY CELLS=$CELLS MODEL=$MODEL";
  python -c "import torch;print('torch', torch.__version__, torch.cuda.get_device_name(0))"; } > "$OUT/settings-gpu$GPU.txt"
log "start: seeds $SEEDS, deadline $(date -d @$DEADLINE '+%F %T')"
read -r -a ALL <<< "$CELLS"
for seed in $SEEDS; do
  run_cell "$seed" ref "$REF"
  n=${#ALL[@]}
  for i in $(seq 0 $((n - 1))); do
    run_cell "$seed" "${ALL[$(( (i + seed) % n ))]}" "$DURATION"
  done
done
log "all seeds finished"
