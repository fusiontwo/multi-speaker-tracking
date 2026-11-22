"""Read the native first TAR member of every published NOTSOFAR 1000-hour train/val shard."""
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tarfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from evaluation.io import digest
from scripts.acquire_notsofar_simulation_crops import INFO,REV
from scripts.serial_experiments import save

ROOT=Path('data_external/mca_joint_context/inventory')


def shard_map(s):
    split,filename=Path(s['path']).parts[-2:]
    folder=ROOT/split
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(filename+'.json')
    if not path.exists():
        uri='https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/'+REV+'/'+s['path']
        # A single small range usually contains PAX metadata, the TAR header and the complete map.
        with requests.Session() as client:
            client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,status_forcelist=(429,500,502,503,504),backoff_factor=1)))
            def fetch(end):
                with client.get(uri,params={'range_start':0,'range_end':end},headers={'Range':f'bytes=0-{end}'},stream=True,timeout=(15,75)) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes 0-{end}/{s["size"]}':raise IOError('Unexpected archive range')
                    raw=r.raw.read(end+2,decode_content=False)
                    if len(raw)!=end+1:raise IOError('Invalid archive response length')
                    return raw
            data=fetch(8191)
            with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as tar:
                member=tar.next()
                if member.name!='utterances.map' or not member.isfile() or not 0<member.size<2**20:
                    raise ValueError('First native member must be the original utterance map')
                needed=member.offset_data+member.size
            if needed>len(data):data=fetch(needed-1)
            blob=data[member.offset_data:needed];entries=json.loads(blob)
        if not isinstance(entries,dict) or not entries or any(not isinstance(n,int) or n<=0 for n in entries.values()):
            raise ValueError('Invalid source/sample roster')
        save(path,dict(revision=REV,shard=s['path'],lfs=s['lfs']['oid'],archive_bytes=s['size'],map_sha256=hashlib.sha256(blob).hexdigest(),tar_prefix_sha256=hashlib.sha256(data).hexdigest(),map_bytes=len(blob),samples=entries))
    record=json.loads(path.read_text())
    if (record['shard'],record['lfs'],record['revision'])!=(s['path'],s['lfs']['oid'],REV):raise ValueError('Changed original archive')
    return path,record


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    tree=sum([json.loads((INFO/f'notsofar_sim1000_tree_page{i}.json').read_text())['data'] for i in [1,2]],[])
    tree=sorted((s for s in tree if s['path'].endswith('.tar') and Path(s['path']).parent.name in ('train','val')),key=lambda s:s['path'])
    if len(tree)!=999:raise ValueError('Incomplete source tree')
    shards={};roster=[];seen={'train':set(),'val':set()}
    with ThreadPoolExecutor(3) as pool:
        for i,(path,record) in enumerate(pool.map(shard_map,tree),1):
            split=Path(record['shard']).parent.name
            for uid,frames in record['samples'].items():
                if uid in seen[split]:raise ValueError('Duplicate original scene in split')
                seen[split].add(uid)
                roster.append(dict(split=split,scene=uid,samples=frames,shard=record['shard']))
            shards[str(path.relative_to(ROOT))]=digest(path)
            if i%50==0:print(i,'of',len(tree),'shards',len(roster),'scenes',flush=True)
    table=ROOT/'original_scenes.csv'
    with table.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['split','scene','samples','shard'])
        writer.writeheader();writer.writerows(roster)
    splits={}
    for split in seen:
        r=[v for v in roster if v['split']==split]
        splits[split]=dict(scenes=len(r),shards=len({v['shard'] for v in r}),samples=sum(v['samples'] for v in r),
                           hours=sum(v['samples'] for v in r)/(16000*3600))
    save(ROOT/'summary.json',dict(splits=splits,revision=REV,scene_ids_in_both_splits=sorted(seen['train']&seen['val']),
         archive_bytes=sum(s['size'] for s in tree),table_sha256=digest(table),shard_receipts=shards,source_sha256=digest(__file__),
         scope='Complete original utterances.map inventory. Sampling frequency of 16 kHz follows the published simulation. Reading the verified first TAR member establishes the roster only. Quantization and source-image verification apply to the actually fetched training and validation samples.'))


if __name__=='__main__':
    main()
