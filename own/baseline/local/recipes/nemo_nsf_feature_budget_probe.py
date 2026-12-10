"""Trace the official streaming forward on duplicate headset input in different feature-extraction subbatches."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def main(device):
    source=json.loads((base/'locks/sources.json').read_text())['nemotron']['commit']
    repo=root/'src/nemotron'
    code=Path(inspect.getfile(SortformerEncLabelModel))
    rel='nemo/collections/asr/models/sortformer_diar_models.py'
    assert code.read_bytes()==subprocess.check_output(['git','-C',repo,'show',source+':'+rel])
    release,=[r for r in json.loads((base/'evidence/releases.json').read_text()) if r['model']=='nemotron' and r['file'].endswith('.nemo')]
    checkpoint=root/'models/nemotron'/release['file']
    assert sha(checkpoint)==release['sha256']
    pair_list=json.loads((base/'evidence/inputs/nemo-nsf-mhm-protocol.json').read_text())['rows']
    roster={Path(r['audio_filepath']).stem:Path(r['audio_filepath']) for r in map(json.loads,
            (root/'outputs/nemo-nsf-mhm-0.32/audio.jsonl').read_text().splitlines())}
    clips=[]
    proof=[]
    for row,side,frames in [(pair_list[0],0,128480),(pair_list[1],0,161760),(pair_list[0],1,128480),(pair_list[2],0,196320)]:
        uid=row['sessions'][side]
        path=roster[uid]
        assert sha(path)==row['mix_sha256']
        samples,rate=sf.read(path,start=0,frames=frames,dtype='float32')
        assert rate==16000 and samples.shape==(frames,)
        clips.append(torch.from_numpy(samples))
        proof.append(dict(session=uid,start=0,frames=frames,raw_sha256=row['mix_sha256'],pcm_f32le_sha256=hashlib.sha256(samples).hexdigest()))
    assert torch.equal(clips[0],clips[2])
    raw=torch.nn.utils.rnn.pad_sequence(clips,batch_first=True)
    lengths=torch.tensor([len(c) for c in clips],dtype=torch.long)
    net=SortformerEncLabelModel.restore_from(str(checkpoint),map_location=torch.device('cpu'))
    dtype=torch.bfloat16 if device=='cuda' else torch.float32
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.12)
    net=net.to(device=device,dtype=dtype).eval()
    assert net.streaming_mode
    net.async_streaming=False
    net.async_pad_to_max=False
    net.sortformer_modules.async_desync_updates=False
    config=dict(chunk_len=3,chunk_left_context=0,chunk_right_context=1,spkcache_len=264,fifo_len=264,spkcache_update_period=222)
    for key,val in config.items():setattr(net.sortformer_modules,key,val)
    net._check_streaming_parameters()
    results={}
    tensors={}
    for name,budget in [('release_default',36000),('split',21)]:
        net.max_batch_dur=budget
        groups=[]
        forward=net.preprocessor.forward
        process=net.process_signal
        def trace_front(**kw):
            groups.append([int(v) for v in kw['length'].tolist()])
            return forward(**kw)
        def trace_signal(**kwargs):
            f,l=process(**kwargs)
            tensors[name]=(f.detach().cpu(),l.detach().cpu())
            return f,l
        with torch.inference_mode(),torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'),patch.object(
                net.preprocessor,'forward',trace_front),patch.object(net,'process_signal',trace_signal):
            post=net(audio_signal=raw.to(device),audio_signal_length=lengths.to(device)).detach().cpu()
        f,l=tensors[name]
        tensors[name]=(f,l,post)
        results[name]=dict(max_batch_dur=budget,feature_groups=groups,feature_dtype=str(f.dtype),
                           feature_shape=list(f.shape),valid_frames=l.tolist(),posterior_shape=list(post.shape),
                           feature_sha256=tensor_sha(f),posterior_sha256=tensor_sha(post))
    ref,l,a=tensors['release_default']
    split,ll,b=tensors['split']
    assert results['release_default']['feature_groups']==[lengths.tolist()]
    assert results['split']['feature_groups']==[lengths[:2].tolist(),lengths[2:3].tolist(),lengths[3:].tolist()]
    assert torch.equal(l,ll) and ref.shape==split.shape and a.shape==b.shape
    details=[]
    for i,n in enumerate(l.tolist()):
        diff=(ref[i,:,:n].float()-split[i,:,:n].float()).abs()
        post=(a[i].float()-b[i].float()).abs()
        details.append(dict(session=proof[i]['session'],valid_feature_values=diff.numel(),changed_feature_values=int((diff>0).sum()),
                            max_feature_delta=float(diff.max()),posterior_values=post.numel(),
                            changed_posteriors=int((post>0).sum()),max_posterior_delta=float(post.max()),
                            different_speaker_activity=int(((a[i]>.5)!=(b[i]>.5)).sum())))
    report=dict(device=device,dtype=str(dtype),hardware=torch.cuda.get_device_name() if device=='cuda' else 'CPU',
                source_commit=source,sortformer_source_sha256=sha(code),checkpoint=release,python=sys.executable,
                torch=str(torch.__version__),latency_s=.32,streaming=config,clips=proof,conditions=results,rows=details,
                scope='Short raw-input control. A 21 s bound exercises the same batch-axis splitting branch as the 3000 s production bound on long meetings.')
    path=base/'evidence/inputs'/('nemo-nsf-feature-budget-'+device+'.json')
    path.write_text(json.dumps(report,indent=2)+'\n')
    print([(r['changed_feature_values'],r['changed_posteriors'],r['different_speaker_activity']) for r in details],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('device',choices=['cpu','cuda'])
    main(p.parse_args().device)
