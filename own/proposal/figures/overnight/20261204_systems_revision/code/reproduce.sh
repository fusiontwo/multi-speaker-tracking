#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd "$(dirname "$0")" && pwd)"
revision="$(dirname "$code_dir")"
proposal="$(cd "$revision/../../.." && pwd)"
py="$proposal/evaluation/.venv/bin/python"
speech="$proposal/acoustic-only/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$proposal"
if [[ "${1:-cached}" == fresh ]]; then
    output="$(dirname "$revision")/${2:?supply a NEW output directory name}"
    [[ "$(dirname "$output")" == "$(dirname "$revision")" ]]
    mkdir "$output"
    cp -a "$code_dir" "$output/code"
    mkdir -p "$output"/{logs,figures,results,source_data}
    cp -a "$revision/results/astra_controls" "$output/results/"
    cp "$revision/README.md" "$revision/MOTIVATION_AND_DESIGN.md" "$revision/METHODS.md" "$output"
    for doc in README.md MOTIVATION_AND_DESIGN.md; do
        sed -i '1a\
원 실험의 고정 연구 메모입니다. 이 재실행의 시간·정량 결과는 새 results와 COST_SCOPE.md에서 확인하세요.' "$output/$doc"
    done
    exec bash "$output/code/reproduce.sh" raw
fi
if [[ "${1:-cached}" == raw ]]; then
    "$py" "$code_dir/audit.py"
    "$py" "$code_dir/conditions.py"
    "$py" "$code_dir/policies.py"
    "$py" "$code_dir/channels.py"
    "$py" "$code_dir/channels.py" --development-routes
    "$py" "$code_dir/channels.py" --all-stage-cost
    "$py" "$code_dir/buffer_controls.py"
    "$py" "$code_dir/stress.py"
    "$py" "$code_dir/geometry.py"
    "$speech" "$code_dir/benchmark.py"
    "$speech" "$code_dir/benchmark.py" --census
    "$speech" "$code_dir/rir_joint.py"
    /usr/bin/python3 -B "$code_dir/language.py"
    "$py" "$code_dir/language_score.py"
    /usr/bin/python3 -B "$code_dir/language.py" --ami
elif [[ "${1:-cached}" != cached ]]; then
    echo "Use cached, or fresh followed by a new sibling directory name" >&2
    exit 2
fi
"$py" "$code_dir/populations.py"
"$py" "$code_dir/statistics_revision.py"
"$py" "$code_dir/stage_score.py"
"$py" "$code_dir/rir_score.py"
"$py" "$code_dir/utility.py"
"$py" "$code_dir/utility_gate.py"
"$py" "$code_dir/track_identity.py"
"$py" "$code_dir/capacity_check.py"
"$py" "$code_dir/transport_capacity.py"
"$py" "$code_dir/sparse_tracks.py"
"$py" "$code_dir/projection.py"
if [[ "${1:-cached}" == raw ]]; then
    "$speech" "$code_dir/track_cost.py"
    frontend="$proposal/../baseline/.artifacts/env/diarizen-gpu/bin/python"
    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$frontend" -B "$code_dir/frontend_cost.py"
    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$frontend" -B "$code_dir/frontend_cost.py" --census
    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$frontend" -B "$code_dir/frontend_cost.py" --paired-pipeline
fi
"$py" "$code_dir/track_cost_score.py"
"$py" "$code_dir/dependence.py"
"$py" "$code_dir/language_score.py"
"$py" "$code_dir/detected_language.py"
"$py" "$code_dir/language_audit.py"
"$py" "$code_dir/cost_report.py"
"$py" "$code_dir/figures.py"
"$py" "$code_dir/audit_index.py"
"$py" "$code_dir/figure_index.py"
"$py" "$code_dir/language_report.py"
"$py" "$code_dir/environment.py"
"$py" "$code_dir/seal.py"
