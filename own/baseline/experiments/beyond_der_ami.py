"""Full-meeting Beyond DER transfer to the two AMI microphone conditions."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np
import soundfile as sf
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest,write_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction

OUT=Path('results/metrics/beyond_der_ami')
CONFIG=Path('configs/beyond_der_ami.json')
LOCAL=Path('/home/yereum/proj/multi-speaker/ami-test-data/amicorpus')
BASE='https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus'


def reference(client,base,relative):
    p=OUT/'references'/relative
    if not p.exists():
        r=client.get(f'{base}/{relative}',timeout=50)
        r.raise_for_status()
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(r.content)
    return p


def fetch_audio(client, name, channel, temporary):
    filename=f'{name}.{channel}.wav'
    url=f'{BASE}/{name}/audio/{filename}'
    local=LOCAL/name/'audio'/filename
    if local.is_file():
        return local,url
    if os.environ.get('MULTISPEAKER_AMI_VERIFIED_TRANSPORT')=='1':
        from scripts.ami_source_prefetch import cached_input
        parent=OUT/name/channel/'complete.json'
        if parent.is_file():
            return cached_input(parent),url
    # The full GET has a separate cache key from any range/header probe.
    with client.get(url+'?download=full',stream=True,timeout=(20,90)) as r:
        r.raise_for_status()
        if r.status_code != 200:
            raise IOError(f'Incomplete HTTP response for {filename}')
        with temporary.open('wb') as f:
            for chunk in r.iter_content(1024**2):
                f.write(chunk)
    return temporary,url


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=args.parse_args()
    cfg=json.loads(CONFIG.read_text())
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    torch.manual_seed(cfg['seed'])
    torch.backends.mha.set_fastpath_enabled(False)  # exact full-context SDPA avoids materializing the native quadratic attention weights
    client=requests.Session()
    client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
    base='https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/'+cfg['revision']
    names=reference(client,base,'lists/test.meetings.txt').read_text().split()
    if len(names)!=16 or len(set(names))!=16:
        raise ValueError('Unexpected evaluation list')
    ckpts={profile:Path(f'checkpoints/beyond_der_local_{profile}/averaged.pt') for profile in cfg['profiles']}
    hashes={k:digest(v) for k,v in ckpts.items()}
    models={k:load_checkpoint(p,a.device) for k,p in ckpts.items()}
    if len({str(x[1]) for x in models.values()})!=1:
        raise ValueError('Feature configuration differs')
    for profile,(_,_,ck) in models.items():
        provenance=ck['training_provenance']
        if (len(ck['averaging'])!=10 or any('ami:' in g.lower() for field in ('train_groups','dev_groups') for g in provenance[field])):
            raise ValueError(f'Checkpoint provenance invalid for {profile}')
    lock=dict(config=cfg,config_sha256=digest(CONFIG),checkpoints=hashes,meetings=names,
              backend=f'{a.device}, torch {torch.__version__}, full-context SDPA',
              source_sha256={p:digest(p) for p in [__file__,'baselines/beyond_der/model.py','baselines/beyond_der/data.py']})
    protocol=OUT/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text())!=lock:
        raise ValueError('AMI protocol changed')
    protocol.write_text(json.dumps(lock,indent=2)+'\n')
    for name in sorted(names):
        rttm=reference(client,base,f'only_words/rttms/test/{name}.rttm')
        uem=reference(client,base,f'uems/test/{name}.uem')
        ranges=[[float(row.split()[2]),float(row.split()[3])] for row in uem.read_text().splitlines()]
        turns=[]
        for i,row in enumerate(rttm.read_text().splitlines()):
            f=row.split()
            if f[0]!='SPEAKER' or f[1]!=name:
                raise ValueError('Invalid AMI reference')
            start,duration=map(float,f[3:5])
            turns.append(dict(utterance_id=f'{name}:{i}',start=start,end=start+duration,duration=duration,
                              speaker=f[7],annotation_kind='word-derived RTTM turn'))
        session=dict(dataset='ami',split='test',session=name,leakage_group=name[:-1],uem=ranges,utterances=turns)
        for channel in cfg['inputs']:
            folder=OUT/name/channel
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/'complete.json').exists():
                continue
            with tempfile.TemporaryDirectory(prefix='ami_input_',dir=OUT) as tmp:
                p,url=fetch_audio(client,name,channel,Path(tmp)/'original.wav')
                with sf.SoundFile(p) as stream:
                    if stream.samplerate!=16000 or stream.channels!=1 or stream.subtype!='PCM_16':
                        raise ValueError(f'Unexpected AMI input header: {p}')
                    audio=stream.read(dtype='float32',always_2d=True)
                    if len(audio)!=stream.frames or not np.isfinite(audio).all():
                        raise ValueError(f'Truncated or nonfinite AMI input: {p}')
                if p.stat().st_size < 2*len(audio) or abs(len(audio)/16000-max(b for _,b in ranges))>1:
                    raise ValueError('Array length differs materially from official meeting UEM')
                input_hash=digest(p)
                n=len(audio)
                start=time.perf_counter()
                feature=features(audio,16000,next(iter(models.values()))[1]).to(a.device)
                del audio
                if a.device=='cuda':
                    torch.cuda.synchronize()
                feature_seconds=time.perf_counter()-start
            receipts=[]
            for profile,(model,_,_) in models.items():
                dest=folder/profile
                dest.mkdir(exist_ok=True)
                if a.device=='cuda':
                    torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                with torch.inference_mode():
                    logits=model(feature[None])
                    count,segments=decode_segments(logits,n/16000)
                    probabilities=logits['existence_logits'][0].sigmoid().cpu().tolist()
                    del logits
                elapsed=time.perf_counter()-start
                metric=diarization(turns,segments,ranges,0.,False)
                metric.update(first_stop=count, exact_first_stop=(count==metric['reference_count']),
                              first_stop_error=count-metric['reference_count'],profile=profile,microphone=channel,
                              duration=n/16000,inference_seconds=elapsed,feature_seconds=feature_seconds,
                              peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else None)
                pred=dict(dataset='ami',session=name,recording=channel,baseline=profile,status='completed',
                          run_id='beyond_der_ami_transfer',checkpoint_sha256=hashes[profile],
                          input_sha256=input_hash,input_url=url,estimated_count=count,
                          segments=segments,existence_probabilities=probabilities)
                (dest/'prediction.json').write_text(json.dumps(pred)+'\n')
                (dest/'metrics.json').write_text(json.dumps(metric)+'\n')
                recs=attach_prediction(session,channel,profile,segments,metric,cfg['activity_miss_threshold'])
                write_jsonl(dest/'turns.jsonl',recs)
                receipts.append(dict(profile=profile,turns=len(recs),metric_sha256=digest(dest/'metrics.json'),
                                     prediction_sha256=digest(dest/'prediction.json'),turns_sha256=digest(dest/'turns.jsonl')))
                print(name,channel,profile,metric['DER'],count,flush=True)
            (folder/'complete.json').write_text(json.dumps(dict(receipts=receipts, input_sha256=input_hash,
                input_url=url, samples=n, rttm_sha256=digest(rttm),uem_sha256=digest(uem),protocol_sha256=digest(protocol)),indent=2))
            del feature
    print('Completed all 16 meetings and both inputs',flush=True)

if __name__=='__main__':
    main()
