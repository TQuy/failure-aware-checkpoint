#!/usr/bin/env bash
# Launch the Week 14b runs on pair N (the 3 December review, points 3 and 4).
#
#   PROJECT=... bash experiments/launch-w14b.sh N      # N = 1, 2 or 3
#
# Pair 1 exists and is started; pairs 2 and 3 are created as spot GPU
# machines. One boot runs: warm-up 5 min, reference 15 min, then the
# failure-aware rule without the slowdown term and with the restore guard at
# one failure per 15 minutes, then DCP at 86 steps at one failure per 60
# minutes, 2 hours each (about 6 h 20 min). Seed N sets the kill times, so
# each run is killed at the same moments as Week 13 seed N.
set -euo pipefail
n=${1:?pair number}
here=$(dirname "$0")
cloud() { bash "$here/cloud.sh" "$@"; }

# a smoke test overrides CELLS, the durations and BACKSTOP_MIN
CELLS=${CELLS:-"ref failure-aware-noslow:900@900 failure-aware-guard:900@900 dcp:86@3600"}
DURATION=${DURATION:-7200}; WARMUP_DURATION=${WARMUP_DURATION:-300}; REF_DURATION=${REF_DURATION:-900}
MATRIX_MIN=380            # 6 h 20 min
BACKSTOP_MIN=${BACKSTOP_MIN:-$((MATRIX_MIN + 50))}

if [[ $n == 1 ]]; then
  cloud start 1
else
  SPOT=1 cloud create "$n"
fi
sleep 60                  # let SSH come up
# the watcher's key (a line user:type key comment), so it can reach this pair
[[ -n ${WATCHER_KEY:-} ]] && cloud add-key "$n" "$WATCHER_KEY"
cloud backstop "$n" "$BACKSTOP_MIN"
[[ $n == 1 ]] || cloud ssh "$n" store "bash -s" < "$here/setup-store.sh"
cloud push "$n"
ip=$(cloud store-ip "$n")
if [[ $n == 1 ]]; then
  cloud ssh "$n" gpu "mountpoint -q /mnt/store || sudo mount -t nfs -o hard,vers=4.2 $ip:/srv/facp /mnt/store; \
    python3 -m pip install -q --user -e ~/facp"
else
  cloud ssh "$n" gpu "bash ~/facp/experiments/setup-gpu.sh $ip"
fi
# a fresh matrix: no results left from a smoke test or an earlier launch
# no training left over from an earlier launch may hold the GPU (bracket: no self-match)
cloud ssh "$n" gpu "pkill -9 -f '[r]un-matrix.sh|[f]acp.supervisor|[t]rain_gpt2' || true; sleep 2; \
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo GPU busy; exit 1; } || true"
cloud ssh "$n" gpu "sudo rm -rf /mnt/store/ckpt-* /mnt/store/results-w14b-seed$n ~/results/w14b-seed$n; df -h /mnt/store | tail -1; free -g | sed -n 2p"
# own subshell with all output redirected, or SSH stays open until the matrix ends
cloud ssh "$n" gpu "cd ~ && (SEED=$n OUT=\$HOME/results/w14b-seed$n CELLS='$CELLS' SHUTDOWN=1 \
  DURATION=$DURATION WARMUP_DURATION=$WARMUP_DURATION REF_DURATION=$REF_DURATION \
  setsid nohup bash ~/facp/experiments/run-matrix.sh > ~/w14b.log 2>&1 < /dev/null &); \
  sleep 20; cat ~/results/w14b-seed$n/matrix.txt"
echo "pair $n launched at $(date -Is); backstop ${BACKSTOP_MIN} min"
