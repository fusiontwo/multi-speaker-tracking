#!/usr/bin/env bash
# Keep retrying incomplete downloads, then verify the entire local corpus.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p .download
exec 9>.download/supervisor.lock
if ! flock -n 9; then
    echo "Another download supervisor is already running." >&2
    exit 2
fi
jobs="${1:-8}"
round=0
while true; do
    round=$((round + 1))
    printf '\n[%s] Download pass %s (jobs=%s)\n' "$(date -Is)" "$round" "$jobs"
    python3 -u download_icsi.py --jobs "$jobs"
    result=$?
    if [ "$result" -eq 0 ]; then
        python3 -u download_icsi.py --verify
        result=$?
        if [ "$result" -eq 0 ]; then
            printf '[%s] ALL FILES DOWNLOADED AND VERIFIED\n' "$(date -Is)"
            exit 0
        fi
    fi
    if [ "$result" -eq 2 ]; then
        echo "Configuration or lock error. See the log above." >&2
        exit 2
    fi
    if ! python3 -c 'import shutil,sys; sys.exit(0 if shutil.disk_usage(".").free >= 2*1024**3 else 1)'; then
        echo "Stopped: less than 2 GiB of free disk space." >&2
        exit 3
    fi
    printf '[%s] Incomplete files will be retried in 60 seconds.\n' "$(date -Is)"
    sleep 60
done
