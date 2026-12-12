#!/bin/bash
# Download the seven SPATEX official test sets (author release, HF dataset Heiheihaha17/SPATEX-testsets)
# at the pinned revision, verify LFS sha256, extract each into its own folder.
set -u
REV=e644e8496c99e74b259bc01e1f098553ae0d0ef9
D=/home/yereum/speech-official-XyMSS1/data/spatex-official-testsets-e644e84
cd $D/archives
python3 - "$D/tree.json" > expected.sha256 <<'PY'
import json,sys
for s in json.load(open(sys.argv[1])): print(s['lfs']['oid'], s['path'].split('/')[-1])
PY
for f in 1_4ch_fixed 3_var_match 4_var_unmatch 9ch_match 9ch_unmatch 10ch_match 10ch_unmatch; do
  for try in 1 2 3 4 5; do
    if [ -f $f.tar.gz ] && grep " $f.tar.gz" expected.sha256 | sha256sum -c --status; then echo "$(date +%T) $f ok"; break; fi
    echo "$(date +%T) $f download try $try"
    curl -sSL --interface wlp9s0 -C - --retry 3 -o $f.tar.gz "https://huggingface.co/datasets/Heiheihaha17/SPATEX-testsets/resolve/$REV/archives/$f.tar.gz"
  done
  grep " $f.tar.gz" expected.sha256 | sha256sum -c || { echo "SHA FAIL $f"; continue; }
  mkdir -p ../extracted/$f && tar -xzf $f.tar.gz -C ../extracted/$f --no-same-owner && echo "$(date +%T) $f extracted"
done
echo DONE
