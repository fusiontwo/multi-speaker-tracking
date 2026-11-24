#!/usr/bin/env bash
# Recover the published x-vector stage of the AMI overlap-aware SC/VB inputs.
set -euo pipefail
if [[ $# != 7 ]]; then
    echo 'Usage: reproduce_dover_xvectors.sh KALDI_RECIPE REFERENCE_RTTM AUDIO_FLACS M12_MODEL_DIR KALDI_BIN PYTHON OUTPUT_DIR' >&2
    exit 2
fi
recipe=$(realpath "$1")/egs/ami/s5c
ref=$(realpath "$2")
audio=$(realpath "$3")
model=$(realpath "$4")
kaldi_bin=$(realpath "$5")
py=$(realpath -s "$6")
out=$(realpath -m "$7")
repo=$(pwd)
mkdir "$out"
cd "$out"
for part in utils steps diarization local conf; do ln -s "$recipe/$part" "$part"; done
export PATH="$out/utils:$out/utils/parallel:$kaldi_bin:$(dirname "$py"):$PATH"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s\n' 'export LC_ALL=C' >path.sh
mkdir -p data/test
"$py" - "$audio" "$repo" <<'PY'
from pathlib import Path
import hashlib,json,sys
import soundfile as sf
a,root=map(Path,sys.argv[1:])
rows=json.loads((root/'docs/rebuild/ami_ihm.json').read_text())
expected=set(json.loads((root/'configs/ami_test_roster.json').read_text())['sessions'])
if len(rows)!=16 or {r['session'] for r in rows}!=expected:raise ValueError('AMI IHM roster')
waves=Path('waves').resolve()
waves.mkdir()
with open('data/test/wav.scp','w') as out:
    for r in sorted(rows,key=lambda x:x['session']):
        f=a/(r['session']+'.flac')
        if hashlib.sha256(f.read_bytes()).hexdigest()!=r['flac_sha256']:raise ValueError(f)
        wav=waves/(r['session']+'.wav')
        with sf.SoundFile(f) as src:
            if (src.samplerate,src.channels,src.subtype)!=(16000,1,'PCM_16'):raise ValueError(f)
            with sf.SoundFile(wav,'w',16000,1,subtype='PCM_16') as dst:
                for block in src.blocks(blocksize=65536,dtype='int16'):dst.write(block)
        print(r['session']+'.Mix-Headset',wav,file=out)
PY
"$py" local/get_all_segments.py "$ref" >data/test/segments
awk '{print $1,$2}' data/test/segments >data/test/utt2spk
utils/utt2spk_to_spk2utt.pl data/test/utt2spk >data/test/spk2utt
utils/fix_data_dir.sh data/test
steps/make_mfcc.sh --mfcc-config conf/mfcc_hires.conf --nj 2 --cmd run.pl data/test
steps/compute_cmvn_stats.sh data/test
local/nnet3/xvector/prepare_feats.sh --nj 2 --cmd run.pl data/test data/test_cmn exp/test_cmn
cp data/test/segments data/test_cmn/segments
utils/fix_data_dir.sh data/test_cmn
diarization/nnet3/xvector/extract_xvectors.sh --cmd run.pl --nj 2 --window 1.5 --period 0.75 --apply-cmn false --min-segment 0.5 "$model" data/test_cmn xvectors
"$py" - "$model" "$ref" <<'PY'
import sys,json,hashlib
from pathlib import Path
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
model,ref=map(Path,sys.argv[1:])
scps=Path('xvectors/xvector.scp').read_text().splitlines()
ids={r.split()[0] for r in scps}
if not ids or len(scps)!=len(ids):raise ValueError('Incomplete x-vector output index')
from collections import Counter
sessions=Counter(k.split('.Mix-Headset')[0] for k in ids)
if len(sessions)!=16:raise ValueError(sessions)
Path('receipt.json').write_text(json.dumps(dict(scope='16 original IHM meetings; oracle SAD; features and embeddings only',windows=len(ids),per_meeting=sessions,reference=sha(ref),model_raw=sha(model/'final.raw'),extract_config=sha(model/'extract.config'),features=sha('conf/mfcc_hires.conf'),embeddings={p.name:sha(p) for p in Path('xvectors').glob('xvector.*.ark')},window_seconds=1.5,period_seconds=.75,min_segment_seconds=.5),indent=2)+'\n')
PY
