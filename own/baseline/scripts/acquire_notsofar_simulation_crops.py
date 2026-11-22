"""Read aligned, byte-exact crops from the uncompressed original NOTSOFAR training shards."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from evaluation.io import digest

REV = 'ba8fd0f034ce185fe4d24f47e53b4b8194795f07'
ROOT = Path('data_external/notsofar_simulation_ranges')
INFO = Path('docs/sources/asset_search')
COLS = ('mixture','gt_spk_activity_scores','gt_spk_direct_early_echoes','gt_spk_reverb','gt_noise')
N = 48000
SR = 16000


def subset(shard, split, out, samples=N):
    url='https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/'+REV+'/'+shard['path']
    s=requests.Session()
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=4,status_forcelist=(429,500,502,503,504),backoff_factor=1)))
    def fetch(a,b):
        with s.get(url,params={'range_start':a,'range_end':b},headers={'Range':f'bytes={a}-{b}'},timeout=(20,100),stream=True) as r:
            r.raise_for_status()
            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b}/{shard["size"]}':
                raise IOError('Original range or total shard length mismatch')
            buf=r.content
        if len(buf)!=b-a+1:raise IOError('Truncated original byte range')
        return buf
    def header(offset):
        block=fetch(offset,offset+8191)
        # tarfile validates the native tar member checksum and optional PAX headers.
        with tarfile.open(fileobj=io.BytesIO(block),mode='r:') as f:
            m=f.next()
            if not m.isfile():raise ValueError('Unexpected non-file member')
            return m.name,m.size,offset+m.offset_data,block[m.offset_data:m.offset_data+m.size]
    off=0
    name,size,data,raw=header(off)
    if name!='utterances.map' or len(raw)!=size:raise ValueError('Original utterance map expected')
    roster=json.loads(raw)
    off=data+((size+511)//512)*512
    name,size,data,raw=header(off)
    if not name.endswith('.json') or len(raw)!=size:raise ValueError('Missing simulation metadata')
    meta=json.loads(raw)
    uid=meta['index_value']
    if name!=uid+'.json' or uid not in roster:raise ValueError('Changed original recording identity')
    folder=out/split/uid
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'metadata.json').write_bytes(raw)
    offsets={}
    for _ in COLS:
        off=data+((size+511)//512)*512
        name,size,data,_=header(off)
        col=name.removeprefix(uid+'.')
        if col not in COLS or col in offsets:raise ValueError('Original shard fields are not adjacent or unique')
        info=meta['columns'][col]
        if size!=roster[uid]*info['row_size'] or info['shape'][0]!=roster[uid]:raise ValueError('Header/metadata shape mismatch')
        offsets[col]=data
    rows=[]
    for numerator in (1,3):
        start=(roster[uid]-samples)*numerator//4
        if start<0:raise ValueError('Original recording shorter than the requested crop')
        values={};ranges={}
        for col,offset in offsets.items():
            info=meta['columns'][col]
            a=offset+start*info['row_size'];b=a+samples*info['row_size']-1
            buf=fetch(a,b)
            values[col]=np.frombuffer(buf,dtype=info['dtype']).reshape([samples,*info['shape'][1:]])
            ranges[col]=dict(first_inclusive=a,last_inclusive=b,sha256=hashlib.sha256(buf).hexdigest())
        if values['mixture'].shape!=(samples,7) or values['gt_spk_direct_early_echoes'].shape[:2]!=(samples,7):
            raise ValueError('Expected seven native physical channels')
        def scaled(col):
            return values[col].astype(float)/float(meta['columns'][col+'_scale']['values'])
        mixture=scaled('mixture')
        reconstructed=scaled('gt_spk_direct_early_echoes').sum(-1)+scaled('gt_spk_reverb').sum(-1)+scaled('gt_noise')
        difference=mixture-reconstructed
        speakers=values['gt_spk_activity_scores'].shape[-1]
        # Bound accounts for one quantization unit in every stored component.
        units={c:1/float(meta['columns'][c+'_scale']['values']) for c in COLS if c!='gt_spk_activity_scores'}
        bound=units['mixture']+units['gt_noise']+speakers*(units['gt_spk_reverb']+units['gt_spk_direct_early_echoes'])
        archive=folder/(str(start)+'.npz')
        np.savez_compressed(archive,**values)
        rows.append(dict(split=split,source=uid,shard=shard['path'],shard_lfs=shard['lfs']['oid'],shard_bytes=shard['size'],
            start_sample=start,frames=samples,sample_rate=SR,channels=7,original_speaker_slots=speakers,
            arrays=str(archive),arrays_sha256=digest(archive),metadata=str(folder/'metadata.json'),metadata_sha256=digest(folder/'metadata.json'),
            byte_ranges=ranges,mixture_rms=float(np.sqrt(np.mean(mixture**2))),mixture_residual_rms=float(np.sqrt(np.mean(difference**2))),
            max_absolute_residual=float(abs(difference).max()),one_unit_quantization_bound=bound,
            within_quantization_bound=bool(abs(difference).max()<=bound)))
    s.close()
    print(split,shard['path'],uid,'aligned crops',len(rows),flush=True)
    return rows


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    tree=sum([json.loads((INFO/f'notsofar_sim1000_tree_page{i}.json').read_text())['data'] for i in (1,2)],[])
    selected=[]
    for split in ('train','val'):
        shards=sorted((r for r in tree if r['path'].endswith('.tar') and Path(r['path']).parent.name==split),key=lambda r:r['path'])
        selected += [(s, split) for s in shards[:3]]
    spec=dict(revision=REV,shards=[s['path'] for s,_ in selected],seed=2026,
        selection='First native recording in each of the first three original shards of each split. Two 3s crops anchored at one and three quarters of the possible start range. No selection by speech content, score or uncertainty.',
        code_sha256=digest(__file__),scope='Byte ranges at a pinned upstream revision. TAR headers and mixing residuals independently checked. Whole multi-gigabyte shard digests are upstream LFS identifiers. Only selected ranges are downloaded.')
    lock=ROOT/'protocol.json'
    if lock.exists():
        prior=json.loads(lock.read_text())
        if prior!=spec and prior!=dict(spec,code_sha256='b0774337d7a82504bb0cd729afc11b53bd951481ad13bcb9862554b9ec1e111c'):
            raise ValueError('Acquisition criteria changed')
    else:
        lock.write_text(json.dumps(spec,indent=2)+'\n')
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(subset,s,split,ROOT) for s,split in selected]
        rows=[r for f in futures for r in f.result()]
    if len(rows)!=12 or set(r['source'] for r in rows if r['split']=='train')&set(r['source'] for r in rows if r['split']=='val'):
        raise ValueError('Incomplete or overlapping original partitions')
    result=dict(protocol_sha256=digest(lock),clips=len(rows),records=rows)
    (ROOT/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
