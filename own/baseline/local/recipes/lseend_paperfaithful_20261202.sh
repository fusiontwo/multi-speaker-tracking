#!/usr/bin/env bash
# LS-EEND paper-faithful track, full runs (PROTOCOL.md "Registered 2026-12-02 01:59 KST: LS-EEND paper-faithful configuration").
# Launch: setsid nohup nice -n 10 bash recipes/lseend_paperfaithful_20261202.sh > LOG 2>&1 < /dev/null &
# Phases: (1) fresh source tree for B; (2) 8 kHz conversion + Kaldi dirs: A, B (-R) and three clock-seeded draws (sequential,
# so that no two draws share a clock second); (3) README inference program + metrics.py for A and B at S = 5, 4, 8 and for the
# draws at S = 5, at most MAXJ processes, a new one only while MemAvailable > 18 GiB; (4) collect.
set -uo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
out=$r/outputs/lseend-paperfaithful-20261202
py=recipes/lseend_paperfaithful_20261202.py
PA=$r/env/lseend/bin/python;                     OA=$r/env/lseend-lightning-overlay;                 TA=$r/src/lseend/LS-EEND
PB=$r/env/lseend-copyinstall-20261130/bin/python; OB=$r/env/lseend-copyinstall-20261130/lightning-overlay; TB=$out/B/tree/LS-EEND
MAXJ=${MAXJ:-4}
cd "$base"
mkdir -p "$out/logs" "$out/A" "$out/B" "$out/dither"
status=$out/logs/status.txt
log(){ echo "$(date '+%F %T') $*" | tee -a "$status"; }
mem_kb(){ awk '/MemAvailable/{print $2}' /proc/meminfo; }
job(){ local name=$1; shift; log "start $name"; if "$@" > "$out/logs/$name.log" 2>&1; then touch "$out/logs/$name.ok"; log "ok $name"; else touch "$out/logs/$name.failed"; log "FAILED $name"; fi; }
launch(){
  local name=$1
  while :; do
    if (( $(jobs -rp | wc -l) < MAXJ + 1 )) && (( $(mem_kb) > 18*1024*1024 )); then break; fi
    sleep 15
  done
  job "$@" &
  sleep 45
}
watchdog(){   # emergency only: MemAvailable < 8 GiB -> stop the newest inference process of this run (its job is marked FAILED)
  while sleep 10; do
    if (( $(mem_kb) < 8*1024*1024 )); then
      pid=$(pgrep -n -f "train_dia_fintun_real.py --configs $out/") && { log "WATCHDOG MemAvailable $(mem_kb) kB: TERM $pid"; kill -TERM "$pid"; sleep 60; }
    fi
  done
}
log "driver start pid $$ MAXJ $MAXJ MemAvailable $(mem_kb) kB"
watchdog & wpid=$!

# (1) fresh tree for B
[[ -d $out/B/tree ]] || job tree-B "$PA" -I -B $py tree --dest "$out/B/tree"
[[ -f $out/logs/tree-B.ok ]] || { log "tree failed, stop"; kill $wpid; exit 1; }

# (2) conversion
for s in test dev; do
  launch prep-A-$s   "$PA" -I -B $py prepare --split $s --dest "$out/A/data-$s" --tree "$TA" --diagnostics
  launch prep-B-$s   "$PB" -I -B $py prepare --split $s --dest "$out/B/data-$s" --tree "$TB"
done
wait_jobs(){ while (( $(jobs -rp | wc -l) > 1 )); do sleep 10; done; }   # the watchdog is the one job left
wait_jobs
for d in 1 2 3; do for s in test dev; do
  job prep-draw$d-$s "$PA" -I -B $py prepare --split $s --dest "$out/dither/draw$d/data-$s" --tree "$TA" --clock-draw
  sleep 2
done; done

# (3) inference + scoring
for S in 5 4 8; do for side in A B; do for s in test dev; do
  if [[ $side == A ]]; then P=$PA; O=$OA; T=$TA; else P=$PB; O=$OB; T=$TB; fi
  launch infer-$side-$s-S$S "$P" -I -B $py infer --data "$out/$side/data-$s" --bound $S --run "$out/$side/run-$s-S$S" --tree "$T" --overlay "$O"
done; done; done
for d in 1 2 3; do for s in test dev; do
  launch infer-draw$d-$s-S5 "$PA" -I -B $py infer --data "$out/dither/draw$d/data-$s" --bound 5 --run "$out/dither/draw$d/run-$s-S5" --tree "$TA" --overlay "$OA"
done; done
wait_jobs

# (4) collect
job collect "$PA" -I -B $py collect
kill $wpid
log "driver end; failed: $(ls "$out"/logs/*.failed 2>/dev/null | wc -l)"
