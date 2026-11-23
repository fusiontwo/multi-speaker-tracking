#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../../.." && pwd)
cd "$base"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$base/.venv/bin/python"
c="$here/code"
out=${DISCOVERY_SPRINT_OUT:-$here}
job() { "$py" "$c/$1.py" "${@:2}"; }
shards() {
    local script=$1
    shift
    local ids=()
    for i in 0 1 2 3; do job "$script" "$@" --shards 4 --shard "$i" & ids+=("$!"); done
    local rc=0
    for pid in "${ids[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
case "$1" in
features)
    mkdir -p "$out"
    if [[ "$out" != "$here" ]]; then cp "$here/config.json" "$out/config.json"; fi
    job cohort
    shards features
    ;;
dev)
    shards reference --split dev
    job calibrate
    job run_policies --split dev
    job active --split dev --workers 2
    job commit_gate calibrate
    job seal_actions dev
    job separator_check --split dev
    job separator_gate calibrate
    job separator_gate seal --split dev
    job equal_cost seal --split dev
    job shared_gallery blind --split dev
    job shared_gallery calibrate
    job gallery_diagnostics fit
    job ownership --split dev --workers 4
    job witness_audit calibrate
    job design
    ;;
blind)
    job run_policies --split test
    job shared_gallery blind --split test
    job anchored blind
    job active --split test --workers 2
    job seal_actions test
    job separator_check --split test
    job separator_gate seal --split test
    job equal_cost seal --split test
    job release_bundle
    ;;
score)
    split=${2:?provide dev or test}
    if [[ "$split" == test ]]; then
        test -s "$out/test_equal_cost_seal.json"
        test -s "$out/anchor_seal.json"
        shards reference --split test
        job ownership --split test --workers 4
    fi
    job evaluate --split "$split"
    job shared_gallery score --split "$split"
    job gallery_diagnostics score --split "$split"
    job commit_gate "$split" --workers 4
    job separator_gate score --split "$split"
    job equal_cost score --split "$split"
    job controlled_tracks --split "$split" --workers 4
    job witness_audit "$split"
    if [[ "$split" == test ]]; then job anchor_report; fi
    job summarize "$split"
    job diagnose "$split"
    ;;
supplements)
    job transfer freeze
    job transfer blind
    job transfer score
    job risk_budget freeze
    job risk_budget blind
    job risk_budget score
    job protected freeze
    job train72 cohort
    job train72 features
    for split in dev test train; do job protected blind --split "$split"; done
    job train72 labels
    for split in dev test train; do job protected score --split "$split"; done
    job reroute acquire --split dev
    job reroute fit
    job reroute blind --split dev
    job reroute score --split dev
    job reroute acquire --split test
    job reroute blind --split test
    job reroute score --split test
    ;;
figures)
    job figures
    /usr/bin/python3 "$c/report_pdf.py"
    ;;
*) echo "usage: $0 {features|dev|blind|score dev|score test|supplements|figures}" >&2; exit 2 ;;
esac
