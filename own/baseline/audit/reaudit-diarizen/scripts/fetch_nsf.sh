#!/usr/bin/env bash
# Download the official NOTSOFAR gt_transcription.json files (eval_small_with_GT: 80 meetings; train 240501.1: 108 meetings)
# from huggingface.co/datasets/microsoft/NOTSOFAR at ba8fd0f, and the paths-info of the 160 single-channel ch0.wav files.
set -u
rev=ba8fd0f034ce185fe4d24f47e53b4b8194795f07
host=huggingface.co
ip=$(dig +short +time=3 +tries=2 -b 192.168.0.20 @192.168.0.1 $host | grep -E '^[0-9.]+$' | head -1)
out=out/nsf
mkdir -p $out/eval_json $out/train_json
get() { curl -sS -f -L --interface wlp9s0 --max-time 120 --resolve "$host:443:$ip" -o "$2" "https://$host/datasets/microsoft/NOTSOFAR/resolve/$rev/$1" || echo "FAILED $1" >&2; }
for m in $(python3 -I -c "import json;print(' '.join(sorted(x['path'].split('/')[-1] for x in json.load(open('$out/tree_240629.1_eval_small_with_GT.json')))))"); do
  [ -s $out/eval_json/$m.json ] || get benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG/$m/gt_transcription.json $out/eval_json/$m.json
done
for m in $(python3 -I -c "import json;print(' '.join(sorted(x['path'].split('/')[-1] for x in json.load(open('$out/tree_240501.1_train.json')))))"); do
  [ -s $out/train_json/$m.json ] || get benchmark-datasets/train_set/240501.1_train/MTG/$m/gt_transcription.json $out/train_json/$m.json
done
# paths-info for the 160 wav files named in the NSF manifest (and their meeting JSONs)
python3 -I -c "
import json
rows=json.load(open('/home/yereum/speech-official-XyMSS1/data/diarization-benchmarks/nsf/manifest.json'))
for r in rows:
    m,d=r['uid'].split('_sc_')
    print(f'benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG/{m}/sc_{d}/ch0.wav')
" > $out/wav_paths.txt
i=0; : > $out/paths_info.jsonl
split -l 40 $out/wav_paths.txt $out/wav_paths_part_
for part in $out/wav_paths_part_*; do
  args=(); while read -r p; do args+=(--data-urlencode "paths=$p"); done < $part
  curl -sS -f --interface wlp9s0 --max-time 120 --resolve "$host:443:$ip" "${args[@]}" "https://$host/api/datasets/microsoft/NOTSOFAR/paths-info/$rev" >> $out/paths_info.jsonl; echo >> $out/paths_info.jsonl
  rm $part
done
ls $out/eval_json | wc -l; ls $out/train_json | wc -l; wc -l $out/paths_info.jsonl
