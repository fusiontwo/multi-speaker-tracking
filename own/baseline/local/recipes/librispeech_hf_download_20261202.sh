#!/bin/bash
# LibriSpeech clean test + train.100 parquet shards from HF openslr/librispeech_asr @71cacbfb (CC BY 4.0), LFS sha256 checked.
# For a possible independent SPATEX fixed-4 retraining (directive 4.4). test is used only to prove byte identity with the
# verified test-clean FLACs before train.100 is trusted.
set -u
REV=71cacbfb7e2354c4226d01e70d77d5fca3d04ba1
D=/home/yereum/speech-official-XyMSS1/data/librispeech-hf-parquet
cd $D
for split in test train.100; do
  python3 -c "
import json,sys
for x in json.load(open('tree-'+sys.argv[1]+'.json')): print(x['lfs']['oid'], x['path'])" $split > expected-$split.sha256
  while read -r oid path; do
    f=$D/$path
    mkdir -p "$(dirname "$f")"
    for try in 1 2 3 4; do
      [ -f "$f" ] && echo "$oid  $f" | sha256sum -c --status && break
      curl -sSL --interface wlp9s0 -C - --retry 3 -o "$f" "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/$REV/$path"
    done
    echo "$oid  $f" | sha256sum -c || echo "SHA FAIL $path"
  done < expected-$split.sha256
done
echo "DONE $(date +%T)"
