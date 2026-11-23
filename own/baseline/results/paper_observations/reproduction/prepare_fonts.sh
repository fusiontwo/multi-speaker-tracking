#!/usr/bin/env bash
set -euo pipefail
baseline_dir=$(realpath "$(dirname "$0")/../../..")
font_dir=${PAPER_TIMES_DIR:-"$baseline_dir/.runtime/observation_fonts"}
verify() {
  (cd "$font_dir" && sha256sum --check --status <<'HASHES'
4e98adeff8ccc8ef4e3ece8d4547e288ff85fdc9c7ca711a4599c234874bbe86  Times.TTF
4357b63cef20c01661a53c5dae70ffd20cb4765503aaed6d38b17a57c5a90bff  Timesbd.TTF
c25ae529b4cecdbca148b6ccb862ee0abad770af8b1fd29c8dba619d1b8da78a  Timesi.TTF
192e1b0d18e90334e999a99f8c32808d6a2e74b3698b8cd90c943c2249a46549  Timesbi.TTF
HASHES
  )
}
if [[ -d "$font_dir" ]] && verify; then exit 0; fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
curl -fLsS --retry 2 'https://downloads.sourceforge.net/project/corefonts/the%20fonts/final/times32.exe' -o "$work/times32.exe"
(cd "$work" && echo 'db56595ec6ef5d3de5c24994f001f03b2a13e37cee27bc25c58f6f43e8f807ab  times32.exe' | sha256sum --check --status)
mkdir -p "$font_dir"
bsdtar -xf "$work/times32.exe" -C "$font_dir" Times.TTF Timesbd.TTF Timesi.TTF Timesbi.TTF
verify
