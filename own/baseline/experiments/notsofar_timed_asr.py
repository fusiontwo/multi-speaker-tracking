"""Produce real, frame-aligned words from the original Kaldi model on NOTSOFAR."""
import argparse
import fcntl
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import soundfile as sf

from evaluation import libricss_original_asr as native
from evaluation.io import digest,read_jsonl,write_jsonl

M=Path('results/metrics')
OUT=M/'notsofar_timed_asr'
CFG=Path('configs/notsofar_timed_asr.json')
AM=Path('/dev/shm/multispeaker_libricss_asr/AM')
WORDS=AM/'lang_test_fglarge/words.txt'
BOUNDARY=AM/'lang_test_fglarge/phones/word_boundary.int'


def align(folder,hyp,grid):
    exe=lambda cmd:str(native.KALDI/cmd)
    cmd=[[exe('lattice-scale'),f"--inv-acoustic-scale={grid['lmwt']}",'ark:'+str(folder/'rescored.ark'),'ark:-'],
         [exe('lattice-add-penalty'),f"--word-ins-penalty={grid['word_insertion_penalty']}",'ark:-','ark:-'],
         [exe('lattice-1best'),'ark:-','ark:-'],
         [exe('lattice-align-words'),str(BOUNDARY),str(AM/'tri6b/final.mdl'),'ark:-','ark:-'],
         [exe('nbest-to-ctm'),'--frame-shift=0.01','ark:-','-']]
    table=folder/'words.ctm'
    native.pipeline(cmd,folder/'ctm.log',table)
    symbols={int(z.rsplit(' ',1)[1]):z.rsplit(' ',1)[0] for z in WORDS.read_text().splitlines()}
    aligned={k:[] for k in hyp}
    for line in table.read_text().splitlines():
        key,_,time_s,duration,word=line.split()
        token=symbols[int(word)]
        if token=='<UNK>':continue
        a=float(time_s);b=a+float(duration)
        if not 0<=a<=b:raise ValueError('Invalid CTM time')
        aligned[key].append(dict(token=token,start=a,end=b))
    for key,body in aligned.items():
        if [z['token'] for z in body]!=hyp[key]:raise ValueError('CTM words differ from the fixed decoder: '+key)
    return aligned


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],default='test');a=ap.parse_args()
    split=a.split;dest=OUT/split;dest.mkdir(parents=True,exist_ok=True)
    guard=(dest/'lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==split}
    if split=='test':
        if not (OUT/'dev/scoring_complete.json').exists():raise ValueError('Development clock and scorer must pass first')
        devices={s['session']:s['recording'] for s in read_jsonl(M/'beyond_der_local/baseline/notsofar/predictions.jsonl')}
        if len(devices)!=129 or set(devices)!=set(sessions):raise ValueError('Test roster mismatch')
    else:
        names=sorted(sessions);sessions={k:sessions[k] for k in (names[0],names[-1])}
        devices={k:sorted(s['recordings'],key=lambda r:(r['channels']!=7,r['recording']))[0]['recording'] for k,s in sessions.items()}
    cfg=json.loads(CFG.read_text());settings=json.loads((M/'libricss_original_asr_dev/summary.json').read_text())['corrected_dev_min']
    grid={k:settings[k] for k in ['lmwt','word_insertion_penalty']}
    protocol=dict(config=digest(CFG),runner=digest(__file__),native_decoder=digest(native.__file__),grid=grid,
        assets={str(p):digest(p) for p in [WORDS,BOUNDARY,AM/'tri6b/final.mdl',AM/'model.mmi.tar']},
        devices=devices,split=split,seed=2026)
    lock=dest/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Changed timed ASR protocol')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    for sid in sorted(sessions):
        folder=dest/sid;folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            seal=json.loads((folder/'complete.json').read_text())
            if digest(folder/'ctm.jsonl')!=seal['word_sha256'] or digest(lock)!=seal['protocol_sha256']:raise ValueError('Stale aligned output')
            continue
        tick=time.perf_counter()
        r=next(q for q in sessions[sid]['recordings'] if q['recording']==devices[sid]);wav=r['audio_paths'][0]
        if r['sample_rate']!=16000 or sf.info(wav).frames!=r['frames']:raise ValueError('Device clock mismatch')
        chunk=cfg['chunk_seconds']*16000;ends=list(range(0,r['frames'],chunk))+[r['frames']]
        if len(ends)>2 and ends[-1]-ends[-2]<800:ends.pop(-2)
        chunks=[dict(decode_id=f'{sid}-{i:04d}',start=lo,end=hi) for i,(lo,hi) in enumerate(zip(ends,ends[1:]))]
        def wave(z):
            src,rate=sf.read(wav,start=z['start'],stop=z['end'],dtype='float32',always_2d=True)
            if rate!=16000 or len(src)!=z['end']-z['start']:raise ValueError('Invalid PCM window')
            return src[:,0]
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            d=Path(tmp)/'decode'
            with patch.object(native,'GRID',[(grid['lmwt'],grid['word_insertion_penalty'])]):
                outputs,receipt=native.decode(chunks,AM,d,device='cpu',provider=wave)
            aligned=align(d,outputs[0]['hypotheses'],grid)
            decisions=[]
            for z in chunks:
                for word in aligned[z['decode_id']]:
                    start=z['start']/16000+word['start'];end=z['start']/16000+word['end']
                    if end>z['end']/16000+.011:raise ValueError('Word outside original chunk')
                    decisions.append(dict(dataset='notsofar',session=sid,recording=r['recording'],chunk=z['decode_id'],
                        word=word['token'],start=start,end=end))
            for filename in ['ctm.log','words.ctm','hypotheses.jsonl','batches.jsonl','decode.log','rescore.log']:(d/filename).replace(folder/filename)
        write_jsonl(folder/'ctm.jsonl',decisions)
        done=dict(session=sid,device=r['recording'],source_sha256=digest(wav),source_seconds=r['frames']/16000,
            chunks=chunks,words=len(decisions),word_sha256=digest(folder/'ctm.jsonl'),native=receipt,
            seconds=time.perf_counter()-tick,protocol_sha256=digest(lock))
        p=folder/'complete.tmp';p.write_text(json.dumps(done,indent=2)+'\n');p.replace(folder/'complete.json')
        print(sid,len(decisions),'CTM words',round(done['seconds'],2),'s',flush=True)
    (dest/'inference_complete.json').write_text(json.dumps(dict(sessions=len(sessions),receipts={k:digest(dest/k/'complete.json') for k in sorted(sessions)}),indent=2)+'\n')


if __name__=='__main__':main()
