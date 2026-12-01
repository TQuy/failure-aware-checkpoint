#!/usr/bin/env bash
# Watch the Week 14 runs on pair 1 from the helper machine, every 10 min.
#
#   source env.sh; cd facp
#   LAUNCHED=<epoch of the start> bash experiments/watch-w14.sh   # inside tmux
#
# The GPU machine runs two matrices in one boot (launch-w14.sh full):
# w14-large (GPT-2 large without kills), then w14-small (GPT-2 small).
# The watcher:
# - copies both results folders from the storage machine every 30 minutes;
# - when w14-small is done: copies the results, stops both machines;
# - when the spot GPU machine stopped early: restarts it and resumes. If
#   w14-large did not finish, its group reruns in full and w14-small follows;
#   otherwise only w14-small resumes. Only if the rerun ends before
#   RESTART_BY, fewer than MAX_RESTARTS restarts so far and the cost
#   estimate is under COST_CAP; otherwise, or after three failed starts in a
#   row, it stops the pair and leaves the decision to the user.
# At HARD_STOP both machines are stopped.
set -uo pipefail
export LC_ALL=C                   # a decimal point, not a comma, for the cost cap

: "${PROJECT:?}" "${SSH_USER:?}" "${WORK:?}"
export PROJECT SSH_USER
n=1
POLL=${POLL:-600}
RESTART_BY=${RESTART_BY:-$(TZ=Asia/Seoul date -d '2026-12-03 18:00' +%s)}
HARD_STOP=${HARD_STOP:-$(TZ=Asia/Seoul date -d '2026-12-03 20:00' +%s)}
MAX_RESTARTS=${MAX_RESTARTS:-2}
COST_CAP=${COST_CAP:-8}           # USD for the whole Week 14 set
GPU_RATE=${GPU_RATE:-0.25}        # USD per hour, spot n1-standard-8 + T4 (estimate)
STORE_RATE=${STORE_RATE:-0.07}    # USD per hour, e2-standard-2 on demand
LAUNCHED=${LAUNCHED:-$(date +%s)} # minutes before the watcher started count in the cost
LARGE_CELLS="ref fixed:17@0 fixed:42@0 fixed:53@0 fixed:83@0 fixed:106@0 fixed:17@0"
SMALL_CELLS="ref checkfreq:0.01@900 checkfreq:0.05@900 failure-aware:900@900"
here=$(cd "$(dirname "$0")" && pwd)
cloud() { timeout 600 bash "$here/cloud.sh" "$@"; }
S=$WORK/watch-w14; R=$WORK/results
mkdir -p "$S" "$R"
log() { echo "$(TZ=Asia/Seoul date '+%m-%d %H:%M') $*" | tee -a "$S/watch.log"; }
get() { cat "$S/$1" 2>/dev/null || echo "${2:-}"; }
put() { echo "$2" > "$S/$1"; }

if [[ ! -f $S/gpu-min ]]; then  # count the time already run before the watcher
  put gpu-min $(( ($(date +%s) - LAUNCHED) / 60 )); put store-min "$(get gpu-min)"
fi
cost() {
  awk -v g="$(get gpu-min 0)" -v s="$(get store-min 0)" -v a="$GPU_RATE" -v b="$STORE_RATE" \
    'BEGIN {printf "%.2f", g/60*a + s/60*b}'
}

pull() {  # into a fresh folder, then swap
  local d tmp
  for d in results-w14-large results-w14-small; do
    tmp=$(mktemp -d "$R/.pull-XXXX")
    if cloud pull-store "$n" "$d" "$tmp" >/dev/null 2>&1 && [[ -d $tmp/$d ]]; then
      rm -rf "${R:?}/$d" && mv "$tmp/$d" "$R/"
    fi
    rm -rf "$tmp"
  done
  log "results copied"
}

done_flag() {  # matrix name -> yes if its matrix.txt says done
  cloud ssh "$n" store "grep -q '^done:' /srv/facp/results-$1/matrix.txt && echo yes" 2>/dev/null | grep -q yes
}

restart() {  # minutes, large_done
  local m=$1 large_done=$2 ip job out
  if ! out=$(cloud start "$n" 2>&1); then
    put startfail $(( $(get startfail 0) + 1 ))
    log "start failed ($(get startfail) in a row): $(grep -v '^ *$' <<< "$out" | tail -1)"
    return 1
  fi
  put startfail 0
  sleep 60
  cloud ssh "$n" gpu "sudo shutdown -h +$((m + 45))"
  cloud ssh "$n" store "sudo shutdown -h +$((m + 75))"
  ip=$(cloud store-ip "$n")
  # the run-matrix.sh with per-repeat folders must be the one on the machine
  cloud ssh "$n" gpu "cat > ~/facp/experiments/run-matrix.sh" < "$here/run-matrix.sh"
  local small="SEED=1 OUT=\$HOME/results/w14-small CELLS=\"$SMALL_CELLS\" SHUTDOWN=1 \
MODEL=gpt2 BATCH=16 DURATION=3600 WARMUP_DURATION=300 REF_DURATION=900 \
RESUME=\$([ -f \$HOME/results/w14-small/settings.env ] && echo 1 || echo 0) bash ~/facp/experiments/run-matrix.sh"
  if [[ $large_done == 1 ]]; then
    job=$small
  else
    job="SEED=1 OUT=\$HOME/results/w14-large RESUME=1 SHUTDOWN=0 CELLS=\"$LARGE_CELLS\" \
bash ~/facp/experiments/run-matrix.sh; $small"
  fi
  cloud ssh "$n" gpu "mountpoint -q /mnt/store || sudo mount -t nfs -o hard,vers=4.2 $ip:/srv/facp /mnt/store; \
    sudo rm -rf /mnt/store/ckpt-*; cd ~ && (setsid nohup bash -c '$job' >> ~/w14.log 2>&1 < /dev/null &); sleep 20; \
    tail -2 ~/results/w14-large/matrix.txt ~/results/w14-small/matrix.txt 2>/dev/null"
  put restarts $(( $(get restarts 0) + 1 ))
  log "restarted and resumed ($([[ $large_done == 1 ]] && echo small only || echo large then small)), $m min left, restart $(get restarts)"
}

end() { pull; cloud stop "$n" >/dev/null 2>&1; put end "$1"; log "$1; machines stopped; estimated cost $(cost) USD"; }

log "watcher started: pair $n, restart by $(TZ=Asia/Seoul date -d @"$RESTART_BY" '+%m-%d %H:%M'), hard stop $(TZ=Asia/Seoul date -d @"$HARD_STOP" '+%m-%d %H:%M'), cost cap $COST_CAP USD"
tick=0
while [[ -z $(get end) ]]; do
  if (( $(date +%s) >= HARD_STOP )); then end "hard stop reached"; break; fi
  gs=$(cloud state "$n" gpu 2>/dev/null); ss=$(cloud state "$n" store 2>/dev/null)
  [[ $gs == RUNNING ]] && put gpu-min $(( $(get gpu-min 0) + POLL / 60 ))
  [[ $ss == RUNNING ]] && put store-min $(( $(get store-min 0) + POLL / 60 ))
  if [[ $ss != RUNNING ]]; then
    log "storage machine is $ss (backstop?); starting it"; cloud start "$n" >/dev/null 2>&1
  elif done_flag w14-small; then
    [[ $gs == RUNNING ]] && sleep 180   # the GPU machine powers itself off 2 min after the end
    end "both matrices done"; break
  else
    case $gs in
      RUNNING|PROVISIONING|STAGING|STOPPING) (( tick % 3 == 0 )) && pull ;;
      TERMINATED|STOPPED|SUSPENDED)
        if done_flag w14-large; then large_done=1; m=200; else large_done=0; m=580; fi
        if (( $(date +%s) + (m + 30) * 60 > RESTART_BY )); then
          end "GPU stopped early, no time to rerun $m min before the cut-off"
        elif (( $(get startfail 0) >= 3 )); then
          end "GPU would not start 3 times in a row (no spot capacity, or the watcher lacks the act-as right)"
        elif (( $(get restarts 0) >= MAX_RESTARTS )); then
          end "GPU stopped early again after $(get restarts) restarts"
        elif awk -v c="$(cost)" -v k="$COST_CAP" 'BEGIN {exit !(c > k)}'; then
          end "cost estimate over $COST_CAP USD"
        else
          log "GPU is $gs before the runs ended (spot stop)"; pull; restart "$m" "$large_done"
        fi ;;
      *) log "GPU state '$gs' (gcloud error?)" ;;
    esac
  fi
  { TZ=Asia/Seoul date '+updated %m-%d %H:%M (GMT+09)'
    echo "pair 1: $(get end running) restarts=$(get restarts 0) gpu_min=$(get gpu-min 0)"
    echo "estimated cost: $(cost) USD"; } > "$S/status.txt"
  [[ -n $(get end) ]] && break
  tick=$((tick + 1)); sleep "$POLL"
done
