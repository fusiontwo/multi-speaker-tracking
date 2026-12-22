#!/bin/bash
set -eu
export THREADS=1
source env.sh
sha256sum -c configs/locked.sha256 configs/contrast.sha256
case "$1" in
 prefix|middle) mapfile -t names < <(python -c 'import json;[print("'"$1"'_"+json.loads(l)["id"]) for l in open("data/splits/real_test.jsonl")]');;
 ali) sha256sum -c configs/ali.sha256 configs/robust.sha256
  mapfile -t names < <(python -c 'import json;[print(r["id"]) for r in json.load(open("data/manifests/ali.json"))]');;
 stress) names=(stress_000{0..3});;
esac
for k in "${names[@]}"; do
 if [[ $k != stress* ]]; then f=results/raw/ac_$k.npz; else f=results/raw/choices_audio_$k.npz; fi
 for attempt in {1..200}; do test -f "$f" && break; sleep 3; done
 test -f "$f"
 if [[ ! -s results/raw/evidence_$k.npz ]]; then python inference/replay.py "$k"; fi
 if [[ ! -s results/raw/contrast_$k.npz ]]; then python inference/contrast.py "$k"; fi
 if [[ $1 == ali && ! -s results/raw/robust_$k.npz ]]; then python inference/robust.py "$k"; fi
 echo "$k completed" 
done
python evaluation/score.py "$1"
if [[ $1 == prefix ]];then python -m models.phase_strict prefix; fi
