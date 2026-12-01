#!/usr/bin/env bash
# Launch the 4 December update runs on pair 1 (Week 14).
#
#   PROJECT=... bash experiments/launch-w14.sh smoke   # start pair 1, 5-min GPT-2 small check
#   PROJECT=... bash experiments/launch-w14.sh full    # the two matrices, then power off
#
# One boot runs two matrices in a row:
#   1. GPT-2 large without kills: warm-up 5 min, reference 15 min, then the
#      two-phase checkpointer at fixed intervals 17 42 53 83 106 17 steps,
#      1 hour each (the second 17 checks step-time drift).
#   2. GPT-2 small: warm-up, reference, then CheckFreq 1%, CheckFreq 5% and
#      the failure-aware rule at one failure per 15 minutes, 1 hour each,
#      sharing kill times (seed 1). The machine powers off at the end.
set -euo pipefail
mode=${1:?smoke or full}
here=$(dirname "$0")
cloud() { bash "$here/cloud.sh" "$@"; }

SMALL_BATCH=${SMALL_BATCH:-16}
LARGE_CELLS="ref fixed:17@0 fixed:42@0 fixed:53@0 fixed:83@0 fixed:106@0 fixed:17@0"
SMALL_CELLS="ref checkfreq:0.01@900 checkfreq:0.05@900 failure-aware:900@900"
MATRIX_MIN=580            # 380 + 200 minutes
BACKSTOP_MIN=660          # 11 hours; storage 30 minutes later

prepare() {  # code, storage mount, nothing left on the GPU
  cloud push 1
  ip=$(cloud store-ip 1)
  cloud ssh 1 gpu "mountpoint -q /mnt/store || sudo mount -t nfs -o hard,vers=4.2 $ip:/srv/facp /mnt/store; \
    python3 -m pip install -q --user -e ~/facp"
  cloud ssh 1 gpu "pkill -9 -f '[r]un-matrix.sh|[f]acp.supervisor|[t]rain_gpt2' || true; sleep 2; \
    nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo GPU busy; exit 1; } || true"
}

case $mode in
  smoke)
    cloud start 1
    sleep 60              # let SSH come up
    cloud backstop 1 "$BACKSTOP_MIN"
    prepare
    cloud ssh 1 gpu "sudo rm -rf /mnt/store/ckpt-* /mnt/store/results-w14-smoke ~/results/w14-smoke; \
      df -h /mnt/store | tail -1; free -g | sed -n 2p"
    # in the foreground: 1 min warm-up, then 5 min CheckFreq 5% with kills every ~2 min
    cloud ssh 1 gpu "cd ~ && SEED=1 OUT=\$HOME/results/w14-smoke CELLS='checkfreq:0.05@120' SHUTDOWN=0 \
      MODEL=gpt2 BATCH=$SMALL_BATCH DURATION=300 WARMUP_DURATION=60 \
      bash ~/facp/experiments/run-matrix.sh > ~/w14-smoke.log 2>&1; \
      cat ~/results/w14-smoke/matrix.txt; tail -5 ~/results/w14-smoke/m120/checkfreq-0-05/train.log; \
      cat ~/results/w14-smoke/m120/checkfreq-0-05/accounting.json; \
      sort -t, -k4 -n ~/results/w14-smoke/memory-*.csv | tail -1"
    ;;
  full)
    prepare
    # the backstop is reset to count from the launch
    cloud backstop 1 "$BACKSTOP_MIN"
    cloud ssh 1 gpu "sudo rm -rf /mnt/store/ckpt-* /mnt/store/results-w14-* ~/results/w14-*"
    # own subshell with all output redirected, or SSH stays open until the matrices end
    cloud ssh 1 gpu "cd ~ && (setsid nohup bash -c '\
      SEED=1 OUT=\$HOME/results/w14-large CELLS=\"$LARGE_CELLS\" SHUTDOWN=0 \
        MODEL=gpt2-large BATCH=4 DURATION=3600 WARMUP_DURATION=300 REF_DURATION=900 \
        bash ~/facp/experiments/run-matrix.sh; \
      SEED=1 OUT=\$HOME/results/w14-small CELLS=\"$SMALL_CELLS\" SHUTDOWN=1 \
        MODEL=gpt2 BATCH=$SMALL_BATCH DURATION=3600 WARMUP_DURATION=300 REF_DURATION=900 \
        bash ~/facp/experiments/run-matrix.sh' > ~/w14.log 2>&1 < /dev/null &); \
      sleep 20; cat ~/results/w14-large/matrix.txt"
    echo "pair 1 launched at $(TZ=Asia/Seoul date -Is); matrices ${MATRIX_MIN} min; backstop ${BACKSTOP_MIN} min"
    ;;
  *) echo "mode must be smoke or full" >&2; exit 1 ;;
esac
