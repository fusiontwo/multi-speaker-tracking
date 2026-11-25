"""Compare the authors' ASR input samples with the original corpus generators on fixed examples."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import soundfile as sf
from lhotse import CutSet
from fetch_reference_assets import acquire

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
acquire('generators')
src=root/'docs/mixture-generators'
sys.path.insert(0,str(src))
import create_librimix_from_metadata as original
metadata=root/'data/dicow-mixture-metadata'
manifests=root/'data/manifests'
speech=root/'data/libri-verified/LibriSpeech'
results={}
with tempfile.TemporaryDirectory() as tmpdir:
    tmp=Path(tmpdir)
    def compare(name,manifest,uid,wav):
        cuts=CutSet.from_file(manifest)
        cut=next(c for c in cuts if c.id==uid)
        audio=cut.load_audio()[0]
        rendered=tmp/(name+'.asr.wav')
        sf.write(rendered,audio,16000,subtype='PCM_16')
        q,rate=sf.read(rendered,dtype='int16')
        ref,rate2=sf.read(wav,dtype='int16')
        assert rate==rate2==16000
        n=min(len(ref),len(q))
        delta=q[:n].astype('int32')-ref[:n]
        results[name]=dict(uid=uid,original_samples=len(ref),but_fit_samples=len(q),unequal_common_samples=int(np.count_nonzero(delta)),
                           max_abs_difference_PCM16=int(np.abs(delta).max()),RMSE_PCM16=float(np.sqrt(np.mean(delta.astype(float)**2))),
                           original_pcm_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),asr_pcm_sha256=hashlib.sha256(q.tobytes()).hexdigest())
        print(name,results[name]['unequal_common_samples'],results[name]['max_abs_difference_PCM16'],len(ref)-len(q),flush=True)
    for count in (1,2,3):
        split=f'test-clean-{count}mix'
        path=metadata/'librispeechmix/list'/(split+'.jsonl')
        row=json.loads(next(path.open()))
        for name in row['wavs']:
            dest=tmp/'ls'/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():dest.symlink_to(speech/Path(name).with_suffix('.flac'))
        one=tmp/(split+'.jsonl')
        one.write_text(json.dumps(row)+'\n')
        subprocess.run([str(root/'env/lseend/bin/python'),str(src/'mix_wavs.py'),str(one),str(tmp/'ls'),str(tmp/'official')],check=True)
        compare(split,manifests/'librispeechmix'/('librispeechmix_cutset_'+split+'.jsonl.gz'),row['id'].split('/')[-1],tmp/'official'/row['mixed_wav'])
        all_metadata=[json.loads(line) for line in path.read_text().splitlines()]
        results[split]['full_roster_with_floor_vs_nearest_sample_difference']=sum(
            any(int(t*16000)!=round(t*16000) for t in item['delays']) for item in all_metadata)
        waves=[sf.read(speech/Path(w).with_suffix('.flac'),dtype='float32')[0] for w in row['wavs']]
        offsets=[round(t*16000) for t in row['delays']]
        reconstruction=np.zeros(max(off+len(w) for off,w in zip(offsets,waves)),dtype='float32')
        for off,w in zip(offsets,waves):reconstruction[off:off+len(w)]+=w
        sample=tmp/(split+'.nearest.wav')
        sf.write(sample,reconstruction,16000,subtype='PCM_16')
        check,rate=sf.read(sample,dtype='int16')
        results[split]['official_delays_seconds']=row['delays']
        results[split]['floor_indices']=[int(t*16000) for t in row['delays']]
        results[split]['nearest_indices']=offsets
        results[split]['nearest_index_mixture_matches_ts_asr_pcm16']=hashlib.sha256(check.tobytes()).hexdigest()==results[split]['asr_pcm_sha256']
    wham=root/'data/wham-test'
    noise_meta={Path(r['member']).name:r['file'] for r in json.loads((wham/'manifest.json').read_text())['files']}
    for count in (2,3):
        name=f'libri{count}mix_test-clean'
        table=pd.read_csv(metadata/'librimix/metadata'/f'Libri{count}Mix'/(name+'.csv'))
        row=table.iloc[0]
        alias=tmp/'wham'/row['noise_path']
        alias.parent.mkdir(parents=True,exist_ok=True)
        if not alias.exists():alias.symlink_to(wham/noise_meta[alias.name])
        uid,gains,waves=original.read_sources(row,count,str(speech),str(tmp/'wham'))
        mixed=original.transform_sources(waves,16000,'max',gains)
        for condition,suffix,signals in [('clean','',mixed[:count]),('both','_noisy',mixed)]:
            reference=tmp/f'{name}-{condition}.wav'
            sf.write(reference,original.mix(signals),16000)
            compare(name+'-'+condition,manifests/'librimix'/('librimix_cutset_'+name+suffix+'.jsonl.gz'),uid,reference)
(base/'evidence/inputs/dicow-mixture-audio-pilots.json').write_text(json.dumps(results,indent=2)+'\n')
