"""Verify and score a pinned test-only redistribution while the original archive streams."""
import gzip
import json
from pathlib import Path
import shutil
import tarfile

import torch
from baselines.beyond_der.run import load_checkpoint
from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from experiments import ramc_transfer as original
from scripts.acquire_librispeech460_local import HashingReader

REV='79d508c3c3de40a0db55135f78113a7dfe6066d2'
URL=f'https://huggingface.co/datasets/EaseZh/magicdata_ramc/resolve/{REV}/test.tar.gz'
LFS='f586de2c855682ddf13aa3ff6905aee007496b2e9501af7f9f1987c8e8eb2156'
OUT=Path('results/metrics/beyond_der_ramc_repack')
PUBLISHER=Path('results/metrics/beyond_der_ramc')


def main():
    import hashlib
    import fcntl
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'writer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=PUBLISHER/'protocol.json'
    spec=json.loads(protocol.read_text())
    roster={Path(v).stem for v in (original.META/'ramc_test.tsv').read_text().splitlines() if v}
    if len(roster)!=43 or spec['runner_sha256']!=digest(original.__file__):
        raise ValueError('Original split or inference recipe changed')
    shutil.copyfile(protocol,OUT/'protocol.json')
    original.OUT=OUT
    torch.set_num_threads(2);torch.manual_seed(spec['seed']);torch.backends.mha.set_fastpath_enabled(False)
    models={}
    for k,checksum in spec['checkpoints'].items():
        path=Path('checkpoints')/('beyond_der_local_'+k)/'averaged.pt'
        if digest(path)!=checksum:raise ValueError('Source model mismatch')
        models[k]=load_checkpoint(path,'cpu')
    wav={};txt={};matched=[]
    with RangeStream(URL,connections=6,chunk_bytes=2*1024**2) as src:
        if src.length!=1774488582:raise ValueError('HF released archive length mismatch')
        reader=HashingReader(src)
        with gzip.GzipFile(fileobj=reader) as gz:
            with tarfile.open(fileobj=gz,mode='r|',bufsize=512*1024) as tar:
                for m in tar:
                    name=Path(m.name)
                    if not m.isfile():continue
                    kind=name.suffix.lower()
                    if kind not in ('.wav','.txt') or name.stem not in roster:continue
                    key=name.stem
                    folder=OUT/key;folder.mkdir(exist_ok=True)
                    payload=tar.extractfile(m).read()
                    sha=hashlib.sha256(payload).hexdigest()
                    if len(payload)!=m.size:raise ValueError('Short test member')
                    records=wav if kind=='.wav' else txt
                    if key in records:raise ValueError('Duplicate test member')
                    records[key]=sha
                    if kind=='.txt':
                        (folder/'reference.txt').write_bytes(payload)
                    else:
                        fixed=PUBLISHER/key/'predictions.json'
                        if fixed.exists():
                            v=json.loads(fixed.read_text())
                            if v['audio_sha256']!=sha:raise ValueError('Redistribution differs from the publisher waveform')
                            shutil.copyfile(fixed,folder/'predictions.json');matched.append(key)
                        original.predict(payload,key,models)
                        print(len(wav),key,len(matched),'original waveform hashes matched',flush=True)
            while gz.read(1024**2):pass
        while reader.read(1024**2):pass
    if reader.sha.hexdigest()!=LFS or reader.bytes!=1774488582 or set(wav)!=roster or set(txt)!=roster:
        raise ValueError('Unverified archive or incomplete frozen test list')
    receipts={k:{n:digest(OUT/k/n) for n in ['predictions.json','reference.txt']} for k in sorted(roster)}
    original.save(OUT/'complete.json',dict(sessions=43,records=129,gzip_crc_verified=True,receipts=receipts,
        archive_sha256=LFS,archive_bytes=reader.bytes,protocol_sha256=digest(OUT/'protocol.json'),transport=URL,
        independently_matched_publisher_audio=sorted(matched),waveforms=wav,references=txt,
        scope='Test-only redistribution, exact original test split and unchanged inference. Original archive-wide waveform and text identity remains separately audited.'))


if __name__=='__main__':
    main()
