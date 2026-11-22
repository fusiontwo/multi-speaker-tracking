"""Frozen local EEND-TA models on the author's corrected VoxConverse v0.3 test partition."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import requests
import soundfile as sf
from stream_unzip import stream_unzip
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from evaluation.metrics import diarization
from evaluation.records import attach_prediction

OUT=Path('results/metrics/beyond_der_voxconverse')
COMMIT='24bf60be297701cd7e4ef18550c6d390c1b87365'
URL='https://mm.kaist.ac.kr/datasets/voxconverse/data/voxconverse_test_wav.zip'
MD5='834558bbd9b1ffd2d4893181556ceddd'
NAMES=['baseline','hybrid_alpha1','hybrid_alpha2']


def get_reference():
    path=OUT/'annotations.zip'
    if not path.exists():
        r=requests.get(f'https://codeload.github.com/joonson/voxconverse/zip/{COMMIT}',timeout=90)
        r.raise_for_status();path.write_bytes(r.content)
    with ZipFile(path) as z:
        result={Path(n).stem:z.read(n) for n in z.namelist() if '/test/' in n and n.endswith('.rttm')}
    if len(result)!=232:raise ValueError('Official VoxConverse v0.3 test partition mismatch')
    return result


def run():
    OUT.mkdir(exist_ok=True)
    refs=get_reference()
    checkpoints={k:Path(f'checkpoints/beyond_der_local_{k}/averaged.pt') for k in NAMES}
    torch.set_num_threads(3);torch.manual_seed(2026)
    torch.backends.mha.set_fastpath_enabled(False)
    device='cpu';models={k:load_checkpoint(p,device) for k,p in checkpoints.items()}
    for _,_,ck in models.values():
        if len(ck['averaging'])!=10 or any('voxconverse' in g.lower() for field in ('dev_groups','train_groups') for g in ck['training_provenance'][field]):
            raise ValueError('Invalid local checkpoint provenance')
    protocol=dict(version='VoxConverse 0.3',author_commit=COMMIT,official_archive=URL,official_MD5=MD5,
        annotation_zip_sha256=digest(OUT/'annotations.zip'),weights={k:digest(p) for k,p in checkpoints.items()},
        source_sha256=digest(__file__),backend='CPU full-context PyTorch '+torch.__version__,seed=2026,
        evaluation='All 232 files, full WAV duration as UEM. Report <=8 and 5–8 reference speaker subsets as in Beyond DER; separately retain >8. Zero collar, overlap included, exact count from first stop. Transfer from local training only.')
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('VoxConverse protocol changed')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    seen=set();full=hashlib.md5();archive_sha=hashlib.sha256();total=0
    # Distinct key avoids a stale intermediary response to a different prior range probe.
    with RangeStream(URL+'?v=03',connections=4,chunk_bytes=4*1024**2) as stream:
        def blocks():
            nonlocal total
            while chunk:=stream.read(256*1024):
                full.update(chunk);archive_sha.update(chunk);total+=len(chunk)
                yield chunk
        stream_iter=blocks()
        for name,size,content in stream_unzip(stream_iter):
            name=name.decode();body=b''.join(content)
            if not name.endswith('.wav') or '__MACOSX' in name or Path(name).name.startswith('._'):continue
            sid=Path(name).stem
            if sid not in refs or sid in seen:raise ValueError('Unexpected audio member '+sid)
            seen.add(sid)
            folder=OUT/sid;folder.mkdir(exist_ok=True)
            sha=hashlib.sha256(body).hexdigest()
            if (folder/'complete.json').exists():
                d=json.loads((folder/'complete.json').read_text())
                if d['audio_sha256']!=sha or d['protocol_sha256']!=digest(lock):raise ValueError('Vox resume source discrepancy')
                continue
            audio,rate=sf.read(io.BytesIO(body),dtype='float32',always_2d=True)
            if rate!=16000 or not np.isfinite(audio).all():raise ValueError('Unexpected audio format')
            uem=[[0.,len(audio)/rate]]
            ref=[]
            for i,line in enumerate(refs[sid].decode().splitlines()):
                f=line.split()
                if not f:continue
                if f[0]!='SPEAKER' or f[1]!=sid:raise ValueError('Mismatched RTTM recording')
                a,du=map(float,f[3:5])
                ref.append(dict(utterance_id=f'{sid}:{i}',start=a,end=a+du,duration=du,speaker=f[7],annotation_kind='RTTM turn'))
            if not ref:raise ValueError('Unlabelled recording')
            s=dict(dataset='voxconverse',session=sid,split='test',leakage_group=sid,uem=uem,utterances=ref)
            start=time.perf_counter()
            feat=features(audio,rate,next(iter(models.values()))[1])
            front=time.perf_counter()-start
            results=[]
            for k,(model,_,_) in models.items():
                start=time.perf_counter()
                with torch.inference_mode():
                    pred=model(feat[None])
                    first,segs=decode_segments(pred,uem[0][1])
                elapsed=time.perf_counter()-start
                m=diarization(ref,segs,uem)
                m.update(profile=k,session=sid,first_stop=first,feature_s=front,model_s=elapsed,audio_s=uem[0][1])
                rows=attach_prediction(s,'original_mono_or_downmix',k,segs,m)
                m.update(miss_turns=sum(r['utterance_level_miss'] for r in rows),turns=len(rows))
                gz=folder/(k+'_turns.jsonl.gz')
                gz.write_bytes(gzip.compress(''.join(json.dumps(r)+'\n' for r in rows).encode(),mtime=0))
                target=folder/(k+'.json')
                target.write_text(json.dumps(dict(segments=segs,existence_logits=pred['existence_logits'][0].tolist(),metric=m))+'\n')
                results.append(dict(profile=k,prediction_metric_sha256=digest(target),turns_sha256=digest(gz)))
            (folder/'complete.json').write_text(json.dumps(dict(audio_sha256=sha,channels=int(audio.shape[1]),protocol_sha256=digest(lock),outputs=results),indent=2))
            print(len(seen),sid,len(ref),flush=True)
        # stream-unzip may stop after the first central-directory header. Include the exact entire HTTP object.
        for _ in stream_iter:pass
    if full.hexdigest()!=MD5 or total!=4272764397 or seen!=set(refs):raise ValueError('Incomplete or unverified VoxConverse archive')
    (OUT/'complete.json').write_text(json.dumps(dict(sessions=len(seen),records=3*len(seen),archive_MD5=full.hexdigest(),
        archive_sha256=archive_sha.hexdigest(),protocol_sha256=digest(lock)),indent=2)+'\n')


if __name__=='__main__':run()
