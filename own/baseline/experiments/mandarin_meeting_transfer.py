"""Read and evaluate original AISHELL-4 / AliMeeting far-field test arrays, one at a time."""
import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
import tempfile
import time

import numpy as np
import requests
import soundfile as sf
import torch
from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest
from evaluation.http_range_stream import RangeStream
from experiments.ramc_transfer import PROFILES,save
from scripts.acquire_librispeech460_local import HashingReader

REV='aada72727856313b19d4a030383c426364931dbf'
REPO='AISHELL/AISHELL-4'
ALI='https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Test_Ali.tar.gz'
M=Path('results/metrics')


def download(url,path,total,expected_hash):
    with requests.get(url,stream=True,timeout=(20,90)) as req,path.open('wb') as f:
        req.raise_for_status()
        for chunk in req.iter_content(2**20):f.write(chunk)
    if path.stat().st_size!=total or digest(path)!=expected_hash:raise ValueError('Publisher asset integrity failure')


def predict(path,root,key,source_hash,models):
    out=root/'predictions'/(key+'.json')
    if out.exists():
        v=json.loads(out.read_text())
        if v['audio_sha256']!=source_hash or v['protocol']!=digest(root/'protocol.json'):raise ValueError('Changed original prediction')
        return
    with Path('results/logs/mandarin_eend_memory.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        tick=time.perf_counter()
        with sf.SoundFile(path) as f:
            if (f.samplerate,f.channels)!=(16000,8):raise ValueError('Expected original eight-channel 16kHz meeting')
            frames=len(f);mono=np.empty((frames,1),np.float32)
            pos=0
            for block in f.blocks(blocksize=16384,dtype='float32',always_2d=True):
                end=pos+len(block)
                mono[pos:end,0]=torch.as_tensor(block).mean(1).numpy();pos=end
        if pos!=frames:raise ValueError('Decoded frame count mismatch')
        read_s=time.perf_counter()-tick;tick=time.perf_counter()
        x=features(mono,16000,models[PROFILES[0]][1]);del mono
        front=time.perf_counter()-tick
        outputs={}
        for name,(model,_,_) in models.items():
            tick=time.perf_counter()
            with torch.inference_mode():
                pred=model(x[None]);n,seg=decode_segments(pred,frames/16000)
            outputs[name]=dict(first_stop=n,segments=seg,existence_logits=pred['existence_logits'][0].tolist(),model_s=time.perf_counter()-tick)
        save(out,dict(session=key,audio_sha256=source_hash,frames=frames,sample_rate=16000,channels=8,decode_and_downmix_s=read_s,
            frontend_s=front,profiles=outputs,protocol=digest(root/'protocol.json')))
        print(key,round(frames/16000,1),'s, three local models',flush=True)


def aishell(root,models):
    api='https://huggingface.co/api/datasets/'+REPO+'/tree/'+REV+'/test/'
    base='https://huggingface.co/datasets/'+REPO+'/resolve/'+REV+'/'
    def entries(dir):
        r=requests.get(api+dir,timeout=30);r.raise_for_status();return r.json()
    aud=entries('wav');refs=entries('TextGrid')
    if len(aud)!=20 or len(refs)!=40:raise ValueError('Official release inventory changed')
    save(root/'original_index.json',dict(audio=aud,annotations=refs))
    keys={Path(v['path']).stem for v in aud}
    if len(keys)!=20 or any({Path(v['path']).stem for v in refs if v['path'].endswith(s)}!=keys for s in ('.TextGrid','.rttm')):
        raise ValueError('Official test references/recordings do not match')
    for v in refs:
        file=root/'references'/Path(v['path']).name
        if not file.exists():
            resp=requests.get(base+v['path'],timeout=30);resp.raise_for_status();file.write_bytes(resp.content)
        buf=file.read_bytes()
        if len(buf)!=v['size'] or hashlib.sha1(f'blob {len(buf)}\0'.encode()+buf).hexdigest()!=v['oid']:
            raise ValueError('Original annotation git blob mismatch')
    with tempfile.TemporaryDirectory(dir=root) as d:
        file=Path(d)/'source.flac'
        for v in aud:
            k=Path(v['path']).stem
            exist=root/'predictions'/(k+'.json')
            if not exist.exists():download(base+v['path']+'?download=true',file,v['size'],v['lfs']['oid'])
            predict(file,root,k,v['lfs']['oid'],models)
            file.unlink(missing_ok=True)
    return dict(sessions=20,revision=REV,original_index_sha256=digest(root/'original_index.json'))


def ali(root,models):
    seen={};annotations={};native_headers={}
    with RangeStream(ALI,connections=4,chunk_bytes=4*1024**2) as stream,tempfile.TemporaryDirectory(dir=root) as d:
        if stream.length!=9555497666:raise ValueError('Official archive size differs')
        reader=HashingReader(stream)
        with gzip.GzipFile(fileobj=reader) as gz:
            with tarfile.open(fileobj=gz,mode='r|',bufsize=512*1024) as tar:
                for m in tar:
                    path=Path(m.name)
                    if not m.isfile() or 'Test_Ali_far' not in path.parts:continue
                    if path.suffix.lower() not in ('.wav','.textgrid'):continue
                    if path.name.startswith('._'):continue
                    k=path.stem
                    if not re.fullmatch(r'R\d+_M\d+(?:_MS\d+)?',k):raise ValueError(f'Unrecognized original meeting {path}')
                    src=tar.extractfile(m)
                    if path.suffix.lower()=='.textgrid':
                        file=root/'references'/(k+'.TextGrid');payload=src.read()
                        file.write_bytes(payload);annotations[k]=digest(file)
                    else:
                        sha=hashlib.sha256();size=0;file=Path(d)/'source.wav'
                        with file.open('wb') as f:
                            while b:=src.read(1024**2):size+=len(b);sha.update(b);f.write(b)
                        if size!=m.size or k in seen:raise ValueError('Changed or repeated original archive member')
                        seen[k]=sha.hexdigest();native_headers[k]=str(path)
                        predict(file,root,k,seen[k],models);file.unlink()
            while gz.read(1024**2):pass
        while reader.read(1024**2):pass
    if reader.bytes!=9555497666 or len(annotations)!=20:raise ValueError('Original test coverage or archive incomplete')
    selections={sid:sorted(k for k in seen if k==sid or k.startswith(sid+'_')) for sid in sorted(annotations)}
    if not all(selections.values()) or len({k for vals in selections.values() for k in vals})!=len(seen):
        raise ValueError('Unable to join far-field arrays to matching original TextGrids')
    save(root/'original_index.json',dict(selections=selections,recordings=seen,refs=annotations,original_paths=native_headers))
    return dict(sessions=20,archive_sha256=reader.sha.hexdigest(),archive_bytes=reader.bytes,gzip_crc_verified=True,
                original_index_sha256=digest(root/'original_index.json'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',choices=['aishell4','alimeeting'],required=True);a=p.parse_args()
    root=M/('beyond_der_'+a.corpus);root.mkdir(exist_ok=True)
    (root/'predictions').mkdir(exist_ok=True);(root/'references').mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(2026);torch.backends.mha.set_fastpath_enabled(False)
    checkpoints={k:Path(f'checkpoints/beyond_der_local_{k}/averaged.pt') for k in PROFILES}
    models={k:load_checkpoint(v,'cpu') for k,v in checkpoints.items()}
    for _,_,ck in models.values():
        if len(ck['averaging'])!=10 or any(a.corpus in g.lower() for k in ('train_groups','dev_groups') for g in ck['training_provenance'][k]):
            raise ValueError('Model provenance or test independence failed')
    spec=dict(source=(REPO+'@'+REV) if a.corpus=='aishell4' else ALI,checkpoints={k:digest(v) for k,v in checkpoints.items()},
        split='Original publisher test only. Both use original eight-channel far-field PCM, mean over recorded channels at native clock, for the mono EEND input. Where several AliMeeting far arrays share a TextGrid, use the lexically first matching recording for the main result and retain other predictions.',
        native_UEM='Full recording. Zero collar, retain overlapping speech. Native corpus annotations. Neither development thresholds nor training use this release.',
        seed=2026,source_sha256=digest(__file__))
    lock=root/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Changed evaluation conditions')
    save(lock,spec)
    info=(aishell if a.corpus=='aishell4' else ali)(root,models)
    info.update(protocol_sha256=digest(lock),prediction_receipts={f.name:digest(f) for f in sorted((root/'predictions').glob('*.json'))})
    save(root/'complete.json',info)
    print(info['sessions'],'meetings completed',flush=True)


if __name__=='__main__':main()
