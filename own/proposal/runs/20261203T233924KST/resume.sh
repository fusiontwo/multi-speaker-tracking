#!/usr/bin/env bash
# Resume this run from its journals inside the original resource envelope.
set -euo pipefail
run_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
project="$(cd -- "$run_dir/../.." && pwd)"
cd "$project"
if [[ -f "$run_dir/closed.json" && -f "$run_dir/artifact_sha256.csv" ]]; then
    cat "$run_dir/closed.json"
    exit 0
fi
deadline="$(python3 -c 'from datetime import datetime; import pathlib,json,sys; print(datetime.fromisoformat(json.loads(pathlib.Path(sys.argv[1]).read_text())["deadline"]).timestamp())' "$run_dir/configs/plan.json")"
before="$(python3 -c 'import sys,time;print(int(time.time()<float(sys.argv[1])))' "$deadline")"
common=(--user --quiet --working-directory="$project" --property=MemorySwapMax=0 --setenv="OVERNIGHT_RUN_ID=$(basename "$run_dir")")
if [[ "$before" == 0 ]]; then
    if systemctl --user is-active --quiet proposal-overnight-closeout.service || systemctl --user is-active --quiet proposal-overnight-expired-closeout.service; then
        exit 0
    fi
    systemd-run "${common[@]}" --unit=proposal-overnight-expired-closeout --property=MemoryHigh=1800M --property=MemoryMax=2600M --property=CPUQuota=80% --property=Nice=18 --property=IOSchedulingClass=idle --wait /usr/bin/python3 common/utils/finalize.py
    exit
fi
start_unit() {
    local unit="$1"
    shift
    if ! systemctl --user is-active --quiet "$unit"; then
        systemd-run "${common[@]}" --unit="$unit" "$@"
    fi
}
if ! systemctl --user is-active --quiet proposal-overnight-20261203-safe; then
    systemd-run "${common[@]}" --collect --wait --unit="proposal-overnight-recovery-check-$$" --property=MemoryMax=650M --property=Nice=19 --property=CPUQuota=75% /usr/bin/python3 common/utils/recovery_check.py
fi
start_unit proposal-overnight-20261203-safe --property=CPUQuota=180% --property=MemoryHigh=21G --property=MemoryMax=24G --property=Nice=18 --property=TasksMax=96 --property=OOMPolicy=stop /usr/bin/python3 common/utils/bounded.py
start_unit proposal-overnight-snapshot --property=CPUQuota=5% --property=MemoryMax=128M --property=Nice=19 /usr/bin/python3 common/utils/watch.py
start_unit proposal-overnight-scores --property=CPUQuota=40% --property=MemoryHigh=1400M --property=MemoryMax=2200M --property=Nice=19 /usr/bin/python3 common/utils/rolling_results.py
astra_count="$(python3 -c 'import pathlib;print(len(list(pathlib.Path("experiments/E03_llm_context/results/20261203T233924KST/astra_context").glob("*.json"))))')"
if (( astra_count < 282 )) && [[ ! -f "$run_dir/checkpoints/astra_quota_blocked.json" ]]; then
    start_unit proposal-overnight-astra-serial --property=CPUQuota=30% --property=MemoryHigh=800M --property=MemoryMax=1400M --property=TasksMax=128 --property=Nice=18 --setenv="PATH=$PATH" --setenv=OVERNIGHT_ASTRA_WORKERS=1 /usr/bin/python3 -u experiments/E03_llm_context/src/astra.py
fi
selective="experiments/E11_adaptive_fusion/results/$(basename "$run_dir")/selective_astra"
if (( astra_count == 282 )) && [[ -f "$selective/blind_requests.json" && ! -f "$selective/calls_complete.json" && ! -f "$run_dir/checkpoints/astra_quota_blocked.json" ]]; then
    start_unit proposal-overnight-astra-selective --property=CPUQuota=30% --property=MemoryHigh=800M --property=MemoryMax=1400M --property=TasksMax=128 --property=Nice=18 --setenv="PATH=$PATH" /usr/bin/python3 -u experiments/E11_adaptive_fusion/src/astra_select_infer.py
fi
dose="experiments/E02_enrollment_ablation/results/$(basename "$run_dir")/astra_dose"
if [[ -f "$selective/calls_complete.json" && -f "$dose/blind_requests.json" && ! -f "$dose/calls_complete.json" && ! -f "$run_dir/checkpoints/astra_quota_blocked.json" ]]; then
    start_unit proposal-overnight-astra-enrollment --property=CPUQuota=30% --property=MemoryHigh=800M --property=MemoryMax=1400M --property=TasksMax=128 --property=Nice=18 --setenv="PATH=$PATH" /usr/bin/python3 -u experiments/E11_adaptive_fusion/src/astra_select_infer.py --panel enrollment
fi
if ! systemctl --user is-active --quiet proposal-overnight-closeout.timer; then
    systemd-run "${common[@]}" --unit=proposal-overnight-closeout --on-calendar='2026-12-04 09:00:05 Asia/Seoul' --timer-property=AccuracySec=1s --property=CPUQuota=80% --property=MemoryHigh=1800M --property=MemoryMax=2600M --property=Nice=18 --property=IOSchedulingClass=idle /usr/bin/python3 common/utils/finalize.py
fi
systemctl --user list-units 'proposal-overnight*' --state=running --no-legend
