"""Prepare original-word-supervised training windows from reproducible USTC room waveforms."""
from collections import defaultdict
import gzip
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
from evaluation.io import digest
from experiments import mca_near_field_render as renderer
from experiments.mca_joint_features import prepare,read
from scripts.notsofar_close_talk_sources import DATA
from scripts.notsofar_nf_schedule import ROOT as SOURCE,RATE
from scripts.serial_experiments import save

CFG=Path('configs/mca_joint_near_field.json')
OUT=Path('results/metrics/mca_joint_near_field')
ROOMS=Path('results/metrics/mca_near_field')


def source_word_times(catalog):
    from json import loads
    publisher={r['path']:r['oid'] for line in (DATA/'remote_inventory.jsonl').open() if (r:=loads(line))['path'].endswith('/gt_transcription.json')}
    annotations={}
    for source in catalog.values():
        root=(Path(source['file']).parents[1]/'gt_transcription.json').as_posix()
        if root in annotations:continue
        raw=(DATA/'raw'/root).read_bytes()
        if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=publisher[root]:raise ValueError('Publisher transcript changed')
        intervals={}
        for turn in loads(raw):
            key=(turn['speaker_id'],int(turn['start_time']*RATE),int(turn['end_time']*RATE))
            words=[(int(a*RATE),int(b*RATE)) for text,a,b in turn['word_timing']]
            if key in intervals and intervals[key]!=words:raise ValueError('Ambiguous original source turn')
            intervals[key]=words
        annotations[root]=intervals
    results={}
    for uid,source in catalog.items():
        root=(Path(source['file']).parents[1]/'gt_transcription.json').as_posix()
        a,b=source['start_sample'],source['end_sample']
        words=annotations[root][source['speaker_id'],a,b]
        results[uid]=[(max(start,a)-a,min(stop,b)-a) for start,stop in words if min(stop,b)>max(start,a)]
    return results


def activity(scene,catalog,words,speakers):
    score=np.full((scene['samples'],3),-1,dtype=np.int8)
    for uid,offset in scene['inputs']:
        src=catalog[uid];slot=speakers.index(src['speaker_id'])
        region=score[offset:offset+src['number_of_samples'],slot]
        np.maximum(region,0,out=region)
        for a,b in words[uid]:score[offset+a:offset+b,slot]=1
    return score


def main():
    cfg=read(CFG);OUT.mkdir(exist_ok=True,parents=True)
    sources={s['utterance_id']:s for s in read(SOURCE/'catalog.json')['sources']};words=source_word_times(sources)
    proofs={};verified=read(SOURCE/'native_audio.json')['source_receipts']
    for s in {v['sha256']:v for v in sources.values()}.values():
        p=SOURCE/'source_receipts'/(s['sha256']+'.json')
        if digest(p)!=verified[s['file']]:raise ValueError('Native audio receipt changed')
        proofs.update(read(p)['clips'])
    round_id=cfg['native_round'];plan=SOURCE/'rounds'/f'{round_id:04d}.json.gz'
    native_dir=ROOMS/'rounds'/f'{round_id:04d}'
    import json
    accepted=[];excluded={};nf_receipts={}
    for idx,scene in enumerate(json.loads(gzip.decompress(plan.read_bytes()))):
        prior=native_dir/f'{idx:04d}.json';proof=read(prior);speakers=proof['speakers']
        if not cfg['min_speakers']<=len(speakers)<=cfg['max_speakers'] or scene['samples']<cfg['frames']:continue
        name=f'nf_{round_id:04d}_{idx:04d}';d=OUT/'inputs'/name;d.mkdir(exist_ok=True,parents=True)
        at=(scene['samples']-cfg['frames'])//2;end=at+cfg['frames']
        tags=activity(scene,sources,words,speakers)[at:end]
        if not np.any(np.all(tags!=0,axis=1)&np.any(tags>0,axis=1)):
            excluded[name]='No determinate active sample in crop';continue
        sig=dict(room=digest(prior),schedule=digest(plan),config=digest(CFG),driver=digest(__file__),frontend=digest('experiments/mca_joint_features.py'),renderer=digest(renderer.__file__))
        receipt=d/'complete.json'
        if not receipt.is_file():
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='nf_training_replay_') as temp:
                # The original simulator saves its example under OUT. Isolate the replay in this process.
                original_out=renderer.OUT
                try:
                    renderer.OUT=Path(temp)
                    repeat=renderer.render(scene,idx,round_id,sources,proofs,True)
                finally:
                    renderer.OUT=original_out
                if repeat['waveform_sha256']!=proof['waveform_sha256']:raise ValueError('Re-rendered training waveform differs')
                root=Path(temp)/'example'
                mix=sf.read(root/'mixture.wav',start=at,stop=end,dtype='int16',always_2d=True)[0]
                early=np.zeros((cfg['frames'],1,3),dtype=np.int16)
                for slot,speaker in enumerate(speakers):
                    early[:,0,slot]=sf.read(root/f'mixture_early_image{speaker}.wav',start=at,stop=end,dtype='int16',always_2d=True)[0][:,0]
            arrays=d/'source.npz';meta=d/'metadata.json'
            np.savez_compressed(arrays,mixture=mix,gt_spk_direct_early_echoes=early,gt_spk_activity_scores=tags)
            save(meta,dict(columns={k:{'values':32768} for k in ('mixture_scale','gt_spk_direct_early_echoes_scale')},
                           source_clock=cfg['supervision'],slots=speakers,source_offsets=scene['inputs']))
            row=dict(split='train',source=name,start_sample=at,arrays=str(arrays),metadata=str(meta),arrays_sha256=digest(arrays),metadata_sha256=digest(meta))
            save(receipt,dict(signature=sig,row=row,**prepare(row,d)))
        result=read(receipt);row=result['row']
        if result['signature']!=sig or digest(row['arrays'])!=row['arrays_sha256'] or digest(row['metadata'])!=row['metadata_sha256']:raise ValueError('Changed NF training crop')
        if result['status']!='ready':
            excluded[name]=result['reason'];continue
        if digest(d/'features.npz')!=result['features_sha256']:raise ValueError('Changed native NF enrollment')
        accepted.append(row);nf_receipts[name]=digest(receipt)
        print('source verified',name,speakers,flush=True)
        if len(accepted)==cfg['rooms']:break
    if len(accepted)!=cfg['rooms']:raise ValueError('Insufficient eligible native training rooms')
    save(OUT/'features.json',dict(records=accepted,exclusions=excluded,receipts=nf_receipts,protocol_sha256=digest(CFG),
         sources_sha256=digest(SOURCE/'native_audio.json'),round_sha256=digest(ROOMS/f'round_{round_id:04d}.json'),scope=cfg['supervision']))


if __name__=='__main__':main()
