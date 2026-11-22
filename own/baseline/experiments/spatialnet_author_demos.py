"""Identify author-published audio in original LibriCSS and decode the released Small and Large outputs."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from evaluation.io import digest,read_jsonl,write_jsonl

M=Path('results/metrics');OUT=M/'spatialnet_author_demos'
ASSET=Path('data_external/spatialnet_author_audio');CONFIG=Path('configs/spatialnet_author_demos.json')


def similarity(x,y):
    x=x.astype(np.float64,copy=False);y=y.astype(np.float64,copy=False)
    gain=(x*y).sum()/(x*x).sum()
    err=np.linalg.norm(y-gain*x)/np.linalg.norm(y)
    least=1.
    for a,b in zip(np.array_split(x,4),np.array_split(y,4)):
        corr=(a*b).sum(0)/np.maximum(np.sqrt((a*a).sum(0)*(b*b).sum(0)),1e-30)
        least=min(least,float(corr.min()))
    return dict(common_gain=float(gain),relative_residual=float(err),min_quarter_channel_corr=least)


def valid(r):
    return r['relative_residual']<.0015 and r['min_quarter_channel_corr']>.999 and r['common_gain']>0


def inputs():
    return {r['utterance_id']:r for split in ('dev','test') for r in read_jsonl(M/('libricss_original_asr_'+split)/'inputs.jsonl')}


def prepare():
    OUT.mkdir(exist_ok=True)
    inv=ASSET/'inventory.json'
    pub=json.loads(inv.read_text());sources=inputs()
    tol=json.loads(CONFIG.read_text())['sample_alignment_tolerance']
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    if len(pub['assets'])!=110 or len(sources)!=5023:raise ValueError('Incomplete comparison inventory')
    attempts=[];cases=[];admissions=[]
    for i in range(1,11):
        path=ASSET/f'LibriCSS_{i}_mix.wav'
        demo,rate=sf.read(path,dtype='float32',always_2d=True);candidates=[]
        for item in sources.values():
            if item['frames']!=len(demo):continue
            w,sr=sf.read(item['path'],dtype='float32',always_2d=True)
            if rate==sr==16000 and demo.shape==w.shape:
                candidates.append(dict(utterance_id=item['utterance_id'],**similarity(w,demo)))
        candidates.sort(key=lambda k:-k['min_quarter_channel_corr'])
        attempts.append(dict(example=i,candidates=candidates))
        if not candidates or not valid(candidates[0]) or len(candidates)>1 and candidates[1]['min_quarter_channel_corr']>=.98:continue
        best=candidates[0];item=sources[best['utterance_id']];local,_=sf.read(item['path'],dtype='float32',always_2d=True)
        session=sessions[item['session']];by_gt={t['utterance_id']:t for t in session['utterances']}
        u=by_gt[item['manifest_utterance_id']]
        rows=[dict(example=i,scope='author_anchor',key=item['utterance_id'],source_id=u['source_utterance_id'],speaker=u['speaker'],start=0,end=len(demo),exact_registration=best)]
        for other in sources.values():
            if other['session']!=item['session'] or other['utterance_id']==item['utterance_id']:continue
            v=by_gt[other['manifest_utterance_id']];offset=round((v['start']-u['start'])*rate)
            if offset < -tol or offset+other['frames']>len(local)+tol:continue
            target,_=sf.read(other['path'],dtype='float32',always_2d=True)
            # Propose the offset on high-energy samples, then verify the entire waveform.
            length=min(4096,len(target));power=np.convolve(np.mean(target[::32]**2,axis=1),np.ones(max(1,length//32)),mode='valid')
            pick=min(len(target)-length,int(power.argmax()*32))
            start=max(0,offset-tol);last=min(len(local)-len(target),offset+tol)
            if last<start:continue
            offsets=np.arange(start,last+1)
            vals=[np.dot(target[pick:pick+length,0],local[j+pick:j+pick+length,0]) /
                  max(np.linalg.norm(local[j+pick:j+pick+length,0]),1e-30) for j in offsets]
            j=int(offsets[int(np.argmax(vals))]);check=similarity(target,local[j:j+len(target)])
            accept=valid(check)
            admissions.append(dict(example=i,key=other['utterance_id'],offset=j,accepted=accept,**check))
            if accept:rows.append(dict(example=i,scope='additional_complete',key=other['utterance_id'],source_id=v['source_utterance_id'],speaker=v['speaker'],start=j,end=j+len(target),exact_registration=check))
        for r in rows:
            q=sources[r['key']];r.update(split=q['split'],session=q['session'],parent=session['leakage_group'],
                raw_source_sha256=q['audio_sha256'],manifest_utterance_id=q['manifest_utterance_id'])
        cases.extend(rows)
    write_jsonl(OUT/'candidate_matches.jsonl',attempts);write_jsonl(OUT/'secondary_alignment.jsonl',admissions);write_jsonl(OUT/'matched.jsonl',cases)
    refs={r['path']:r['sha256'] for r in pub['assets'] if 'LibriCSS_' in r['path']}
    for path,h in refs.items():
        if digest(path)!=h:raise ValueError('Changed published WAV')
    protocol=dict(config_sha256=digest(CONFIG),inputs_sha256=digest(OUT/'matched.jsonl'),publisher_inventory_sha256=digest(inv),waves=refs,
        match_attempts_sha256=digest(OUT/'candidate_matches.jsonl'),secondary_sha256=digest(OUT/'secondary_alignment.jsonl'),
        weight_sha256=digest(M/'spatialnet_thousand_updates_libricss/model.pt'),development_sha256=digest(M/'libricss_original_asr_dev/summary.json'),runner=digest(__file__))
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Changed frozen demonstration')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    print('source-verified records',len(cases),'anchors',sum(r['scope']=='author_anchor' for r in cases),flush=True)


def run():
    import torch
    from baselines.spatialnet.system import SpatialSystem
    from baselines.spatialnet.continuous import stitch
    from experiments.spatialnet_selective_asr import recognize
    proto=json.loads((OUT/'protocol.json').read_text());cases=read_jsonl(OUT/'matched.jsonl')
    snap=M/'spatialnet_thousand_updates_libricss/model.pt'
    if digest(snap)!=proto['weight_sha256'] or digest(OUT/'matched.jsonl')!=proto['inputs_sha256'] or proto['runner']!=digest(__file__):raise ValueError('Changed assets')
    settings=json.loads((M/'libricss_original_asr_dev/summary.json').read_text())['corrected_dev_min']
    frozen={key:settings[key] for key in ['lmwt','word_insertion_penalty']}
    state=torch.load(snap,weights_only=True,map_location='cpu');net=SpatialSystem(state['config'])
    net.load_state_dict(state['state_dict'],strict=True);net.eval();torch.set_num_threads(2);torch.manual_seed(2026)
    sources=inputs();dest=OUT/'crops';dest.mkdir(exist_ok=True)
    decodes=[];traces=[]
    for i in sorted({r['example'] for r in cases}):
        selected=[r for r in cases if r['example']==i];primary=next(r for r in selected if r['scope']=='author_anchor')
        original,_=sf.read(sources[primary['key']]['path'],dtype='float32',always_2d=True)
        raw,_=sf.read(ASSET/f'LibriCSS_{i}_mix.wav',dtype='float32',always_2d=True)
        waves={'original_raw':original[:,0],'author_raw':raw[:,0]}
        with torch.inference_mode():local,_=stitch(torch.from_numpy(original.T),net,sample_rate=16000)
        for stream in (0,1):
            waves['local_'+str(stream)]=local[stream].numpy()
            for kind in ('small','large'):
                y,rate=sf.read(ASSET/f'LibriCSS_{i}_{kind}_{stream}.wav',dtype='float32')
                if rate!=16000 or y.shape!=(len(raw),):raise ValueError('Published stream has a different clock')
                waves[kind+'_'+str(stream)]=y
        for r in selected:
            for kind,signal in waves.items():
                identity='d'+str(i)+'_'+r['key']+'_'+kind
                path=dest/(identity+'.wav');sf.write(path,signal[r['start']:r['end']],16000,subtype='FLOAT')
                decodes.append(dict(decode_id=identity,path=str(path),channel=0))
                traces.append(dict(example=i,key=r['key'],action=kind,id=identity,wave_sha256=digest(path)))
    tick=time.perf_counter()
    outputs=recognize(decodes,OUT/'asr',frozen)
    write_jsonl(OUT/'outputs.jsonl',[dict(r,**outputs[r['id']]) for r in traces])
    (OUT/'decoding_complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,asr_settings=frozen,
        paths=len(traces),protocol_sha256=digest(OUT/'protocol.json'),ledger_sha256=digest(OUT/'outputs.jsonl')),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','infer']);a=parser.parse_args()
    if a.action=='prepare':prepare()
    else:run()
