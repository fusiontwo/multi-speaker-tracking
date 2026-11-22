"""Score the frozen operating points on full recordings, with count-only and ID-oracle diagnostics."""
import argparse
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import torch
from baselines.beyond_der.data import features
from baselines.beyond_der.losses import first_stop
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.io import digest,read_jsonl,load_audio
from evaluation.intervals import by_speaker
from experiments.qualify_beyond_activity import WEIGHT, MANIFEST
from experiments.method_audit_beyond import OUT
from experiments.method_audit_beyond_batch import batch_stats
from experiments.four_beyond_validation import score,aggregate,locata
from scripts.serial_experiments import save


def main(mode):
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    if mode=='original_dev':
        weight=WEIGHT
        q=json.loads(Path('results/metrics/baseline_qualification/beyond_der/dev_threshold.json').read_text())['threshold']
        profiles=['running','per_record']
        splits=['notsofar_dev']
    else:
        weight=OUT/('real_'+mode)/'averaged.pt'
        q=.5
        profiles=['running']
        splits=['notsofar_test','locata_eval']
    model,front,_=load_checkpoint(weight,'cpu')
    target=OUT/('eval_'+mode);target.mkdir(exist_ok=True)
    datasets=read_jsonl(MANIFEST);summary={}
    with torch.inference_mode():
        for split in splits:
            if split=='locata_eval':
                keys=sorted(p.parent for p in Path('data_external/locata/eval').glob('task[12]/*/benchmark2/audio_array_benchmark2.wav'))
            else:
                keys=[s for s in datasets if s['dataset']=='notsofar' and s['split']==split.split('_')[1]]
            assert len(keys)=={'locata_eval':26,'notsofar_test':129,'notsofar_dev':36}[split]
            records=[]
            for ix,key in enumerate(keys):
                if split=='locata_eval':
                    x,turns,uem=locata(key);sid=str(key)
                else:
                    x,sr=load_audio(select_recording(key));assert sr==16000
                    turns,uem,sid=key['utterances'],key['uem'],key['session']
                f=features(x,16000,front);dur=len(x)/16000
                for profile in profiles:
                    with (batch_stats(model) if profile=='per_record' else nullcontext()):
                        o=model(f[None])
                    probs=o['activity_logits'][0].sigmoid().numpy();z=o['existence_logits'][0]
                    count=first_stop(z,.5)
                    for oracle in ([False,True] if mode=='original_dev' else [False]):
                        k=len(by_speaker(turns,uem)) if oracle else count
                        row,_=score(probs,k,dur,turns,uem,q)
                        records.append(dict(session=sid,profile=profile,oracle_count=oracle,
                                            native_count=count,existence=z.sigmoid().tolist(),**row))
                if ix%30==0:print(mode,split,ix,flush=True)
            save(target/(split+'.json'),records)
            for profile in profiles:
                for oracle in {r['oracle_count'] for r in records}:
                    g=[r for r in records if r['profile']==profile and r['oracle_count']==oracle]
                    summary[f'{split}/{profile}/'+('oracle' if oracle else 'native')]=dict(**aggregate(g),
                        count_hist=dict(Counter(r['native_count'] for r in g)))
        save(target/'summary.json',dict(weights=digest(weight),activity=q,existence=.5,results=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['original_dev','physical','serial']);main(p.parse_args().mode)
