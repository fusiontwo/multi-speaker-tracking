#!/usr/bin/env bash
# Decode an ICSI SPHERE/shorten file and play it without saving a full WAV.
set -euo pipefail
if [ "$#" -ne 1 ]; then
    echo "Usage: bash play_sph.sh Signals/Bdb001/chan2.sph" >&2
    exit 2
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
decoder="$script_dir/tools/sph2pipe-2.5/sph2pipe"
if [ ! -x "$decoder" ]; then
    echo "Decoder missing. Build it with: make -C $script_dir/tools/sph2pipe-2.5" >&2
    exit 1
fi
if [ ! -f "$1" ]; then
    echo "File not found (it may still be downloading): $1" >&2
    exit 1
fi
"$decoder" -f wav -p "$1" | ffplay -loglevel warning -nodisp -autoexit -i pipe:0
