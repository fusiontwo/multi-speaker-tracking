#!/usr/bin/env bash
# Launch a research job under the shared, kernel-enforced workstation budget.
# Parse the whole job before waiting on the GPU or systemd.
run_guarded() {
set -euo pipefail
gpu=0
if [[ ${1:-} == --gpu ]]; then gpu=1; shift; fi
if (( $# == 0 )); then echo "usage: $0 [--gpu] COMMAND [ARG ...]" >&2; exit 2; fi
slice=msbaseline.slice
systemctl --user start "$slice"
systemctl --user set-property --runtime "$slice" MemoryAccounting=yes MemoryHigh=24G MemoryMax=28G MemorySwapMax=512M
group=$(systemctl --user show "$slice" --property=ControlGroup --value)
parent=/sys/fs/cgroup$group
[[ $(<"$parent/memory.max") == 30064771072 && $(<"$parent/memory.high") == 25769803776 && $(<"$parent/memory.swap.max") == 536870912 ]]
# Leave room for the desktop and unrelated user jobs before a new launch.
available_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
if (( available_kib < 12*1024*1024 )); then
    echo "Deferred launch: less than 12 GiB host memory available" >&2
    exit 75
fi
command=(/usr/bin/python3 -m scripts.gpu_headroom --cpu "$@")
if (( gpu )); then
    command=(/usr/bin/flock --exclusive "${XDG_RUNTIME_DIR:?}/msbaseline-gpu.lock" /usr/bin/python3 -m scripts.gpu_headroom "$@")
    if [[ " $* " == *" evaluation.rebuild.aishell_long "* && " $* " != *" --audio-chunk-batch 2 "* ]]; then
        command=(/usr/bin/python3 -m scripts.lock_experiment_devices /usr/bin/python3 -m scripts.gpu_headroom "$@")
    fi
else
    case " $* " in
        *" scripts.audit_beyond_count "*" --rescore-to "*)
            command=(/usr/bin/flock --exclusive "${XDG_RUNTIME_DIR:?}/msbaseline-prediction-rescore.lock" "${command[@]}") ;;
        *" scripts.reproduce_libricss_gss gss "*"--activity-framing upstream-majority "*"--session "*)
            command=(/usr/bin/flock --exclusive "${XDG_RUNTIME_DIR:?}/msbaseline-gss-framing.lock" "${command[@]}") ;;
        *" scripts.replay_patse_control_isolated "*|*" baselines.diarizen.run "*"--device cpu "*)
            command=(/usr/bin/flock --exclusive "${XDG_RUNTIME_DIR:?}/msbaseline-large-cpu-model.lock" "${command[@]}") ;;
        *" scripts.audit_beyond_count "*" --dataset magicdata-ramc "*" --memory-efficient-attention "*)
            command=(/usr/bin/flock --exclusive "${XDG_RUNTIME_DIR:?}/msbaseline-ramc-cpu.lock" "${command[@]}") ;;
        *" scripts.audit_beyond_count "*|*" src.training.run_testsets "*|*" scripts.reproduce_libricss_gss gss "*|*" baselines.spatiospectral_diarization.paper_libricss "*|*" baselines.spatiospectral_diarization.paper_libriwasn "*|*" scripts.replay_ls_eend_conditions "*|*independent_spatial_replay*" --stage decode "*)
            command=(/usr/bin/flock --exclusive "${XDG_RUNTIME_DIR:?}/msbaseline-heavy-cpu.lock" "${command[@]}") ;;
    esac
fi
receipt=$(mktemp "${XDG_RUNTIME_DIR:?}/msbaseline-exit.XXXXXXXX")
trap 'rm -f "$receipt"' EXIT
service_memory=16G
if [[ " $* " == *" scripts.replay_beyond_short "* ]]; then service_memory=3G; fi
if [[ " $* " == *" scripts.audit_beyond_count "*" --rescore-to "* ]]; then service_memory=4G; fi
if [[ " $* " == *" scripts.audit_beyond_count "*" --dataset magicdata-ramc "*" --memory-efficient-attention "* ]]; then service_memory=4G; fi
systemd-run --user --slice="$slice" --working-directory="$PWD" --wait --pipe --collect \
    --property=OOMPolicy=kill --property="MemoryMax=$service_memory" --property=MemorySwapMax=256M \
    --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
    --setenv=NUMEXPR_NUM_THREADS=1 --setenv="BASELINE_EXIT_RECEIPT=$receipt" -- "${command[@]}"
# A systemd service stopped externally can report success even when its command never completed.
if [[ ! -s $receipt ]]; then
    echo "Experiment ended without a completion status from the resource monitor" >&2
    exit 143
fi
exit "$(<"$receipt")"
}
run_guarded "$@"
