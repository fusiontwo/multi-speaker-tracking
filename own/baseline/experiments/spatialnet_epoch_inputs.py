"""Stage only the FLACs selected by the unmodified sampler for the remainder of epoch one."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

from evaluation.io import digest
from evaluation.http_range_stream import RangeStream
from scripts.acquire_librispeech460_local import HashingReader
from scripts.serial_experiments import save

OUT = Path('results/metrics/spatialnet_first_epoch_inputs')
RUN = Path('results/metrics/spatialnet_full_source_recovery')
DATA = Path('data_external/spatialnet_original')
CACHE = Path('/dev/shm/multispeaker_spatialnet_first_epoch')
LIMIT = 7*1024**3


def plan():
    import torch
    from baselines.spatialnet.verified_source import recovered_datasets
    from data_loaders.utils.my_distributed_sampler import MyDistributedSampler
    cfg = Path('configs/spatialnet_recovered_original.json')
    train, _, audit = recovered_datasets(json.loads(cfg.read_text()))
    if audit != json.loads((RUN/'asset_audit.json').read_text()):
        raise ValueError('Original training inventory or simulator changed')
    history = json.loads((RUN/'protocol.json').read_text())
    ck = RUN/'milestone_2100.pt'
    weights = torch.load(ck,map_location='cpu',weights_only=True)
    if weights['updates'] != weights['next_batch'] or weights['updates'] != 2100 or weights['epoch'] != 1 or weights['protocol_sha256'] != digest(RUN/'protocol.json'):
        raise ValueError('Unexpected checkpoint or sampler position')
    sampler=MyDistributedSampler(train,seed=history['seed'],shuffle=True)
    sampler.set_epoch(0)
    sequence=list(sampler)
    size=history['batch_size']
    if len(sequence)!=20000 or size!=2:
        raise ValueError('Unexpected epoch or batch length')
    rows={}; visits=0
    for _,seed in sequence[size*weights['next_batch']:]:
        for ix in train.uttrs.selected_indices(seed):
            source=train.uttrs.rows[ix]
            sid=source['id']
            h,n=train.uttrs.hashes[sid]
            if source['role']!='train':
                raise ValueError('Source belongs to a different partition')
            rows.setdefault(sid,dict(subset=source['subset'],sha256=h,bytes=n))
            visits+=1
    nbytes=sum(r['bytes'] for r in rows.values())
    if nbytes>LIMIT:
        raise ValueError('Selected files exceed the bounded volatile working set')
    f=OUT/'files.json';save(f,rows)
    save(OUT/'plan.json',dict(files=len(rows),bytes=nbytes,source_visits=visits,remaining_mixtures=len(sequence)-size*2100,
               remaining_updates=len(sequence)//size-2100,limit_bytes=LIMIT,checkpoint_sha256=digest(ck),
               protocol_sha256=digest(RUN/'protocol.json'),files_sha256=digest(f),code_sha256=digest(__file__),
               scope='Only the exact original speech sources selected for the remaining first-epoch batches. The original sampler, model, optimizer, and input verification stay active. The training can always read remotely on a cache miss.'))


def room():
    mem={k.split(':')[0]:int(k.split()[1])*1024 for k in Path('/proc/meminfo').read_text().splitlines()}
    return mem['MemAvailable']>=23*1024**3 and shutil.disk_usage('/dev/shm').free>=9*1024**3


def stage_all():
    spec=json.loads((OUT/'plan.json').read_text())
    if digest(OUT/'files.json')!=spec['files_sha256'] or spec['code_sha256']!=digest(__file__):
        raise ValueError('Changed working-set registration')
    wanted=json.loads((OUT/'files.json').read_text())
    CACHE.mkdir(exist_ok=True)
    target=DATA/'audio_cache/train'
    opened=json.loads(Path('results/logs/spatialnet_complete_source_integrity.json').read_text())['subsets']
    for source in opened:
        subset=source['subset']
        expected={k:v for k,v in wanted.items() if v['subset']=='train-clean-'+subset}
        def correct(p,k):
            st=p.stat()
            return st.st_size==expected[k]['bytes'] and digest(p)==expected[k]['sha256']
        pinned=OUT/(subset+'.json')
        if pinned.exists() and all((target/(k+'.flac')).is_file() and correct(target/(k+'.flac'),k) for k in expected):
            continue
        seen=set()
        url=f'https://www.openslr.org/resources/12/train-clean-{subset}.tar.gz'
        with RangeStream(url,connections=8,chunk_bytes=8*1024**2) as stream:
            reader=HashingReader(stream)
            with gzip.GzipFile(fileobj=reader) as gz:
                with tarfile.open(fileobj=gz,mode='r|',bufsize=512*1024) as tar:
                    for member in tar:
                        name=Path(member.name)
                        if not member.isfile() or name.suffix!='.flac' or name.stem not in expected:
                            continue
                        k=name.stem
                        if k in seen or member.size!=expected[k]['bytes']:
                            raise ValueError('Duplicate or wrong-size original member')
                        body=tar.extractfile(member).read()
                        if hashlib.sha256(body).hexdigest()!=expected[k]['sha256']:
                            raise ValueError('Unexpected original waveform')
                        link=target/name.name;physical=CACHE/name.name
                        if link.is_file():
                            if not correct(link,k):
                                raise ValueError('Conflicting existing cached waveform')
                        else:
                            while not room():
                                time.sleep(20)
                            tmp=physical.with_suffix('.partial')
                            tmp.write_bytes(body);tmp.replace(physical)
                            if link.is_symlink():
                                if os.readlink(link)!=str(physical):
                                    raise ValueError('Unrecognized dangling source link')
                            else:
                                link.symlink_to(physical)
                            if not correct(link,k):
                                raise ValueError('Placed original failed verification')
                        seen.add(k)
                        if len(seen)%500==0:print(subset,len(seen),len(expected),reader.bytes,flush=True)
                while gz.read(1024**2):pass
            while reader.read(1024**2):pass
        if seen!=set(expected) or reader.md5.hexdigest()!=source['archive_md5'] or reader.sha.hexdigest()!=source['archive_sha256']:
            raise ValueError('Archive or selected member inventory mismatch')
        save(pinned,dict(subset=subset,files=len(seen),bytes=sum(expected[k]['bytes'] for k in seen),
                         url=url,archive_md5=reader.md5.hexdigest(),archive_sha256=reader.sha.hexdigest(),compressed_bytes=reader.bytes))
    save(OUT/'complete.json',dict(selected_bytes=spec['bytes'],selected_files=spec['files'],plan_sha256=digest(OUT/'plan.json'),
         subsets={s['subset']:digest(OUT/(s['subset']+'.json')) for s in opened},scope='Content-verified temporary cache at acquisition time. On reboot the trainer can fetch and verify missing original bytes.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['plan','prefetch'])
    mode=parser.parse_args().mode
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if mode=='plan':plan()
    else:stage_all()
