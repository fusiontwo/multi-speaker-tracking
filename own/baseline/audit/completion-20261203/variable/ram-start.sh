#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/variable
if [[ -s "$src/ram-storage.path" ]]; then
    stage=$(cat "$src/ram-storage.path")
    [[ -d $stage ]]
else
    stage=$(mktemp -d /dev/shm/spatex-variable-b-XXXXXXXX)
    echo "$stage" > "$src/ram-storage.path"
fi
if ! systemctl --user --quiet is-active spatex-variable-ram-b-1203; then
    systemd-run --user --collect --unit=spatex-variable-ram-b-1203 -p "WorkingDirectory=$base" -p MemoryMax=4G -p MemorySwapMax=0 -p Nice=15 /bin/bash "$src/ram-dispatch.sh" "$stage"
fi
if ! systemctl --user --quiet is-active spatex-variable-archive-b-1203; then
    systemd-run --user --collect --unit=spatex-variable-archive-b-1203 -p "WorkingDirectory=$base" -p MemoryMax=384M -p MemorySwapMax=0 -p Nice=15 /usr/bin/env OPENBLAS_NUM_THREADS=1 "$base/.artifacts/env/data/bin/python" -IB "$src/ram_commit.py" "$stage"
fi
