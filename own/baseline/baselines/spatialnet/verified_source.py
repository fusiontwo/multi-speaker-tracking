"""Fetch a sampled LibriSpeech FLAC only if its bytes match the original OpenSLR tar member."""
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import threading
from urllib.parse import urlparse
import fsspec
import pyarrow.parquet as pq
import requests

from .runtime import activate
activate()
from .streaming_data import RemoteSpeech, datasets
from evaluation.io import digest

DATA=Path('data_external/spatialnet_original')
ORIGINAL=Path('results/logs/spatialnet_complete_source_integrity.json')


class VerifiedSpeech:
    selected_indices=RemoteSpeech.selected_indices

    def __init__(self, rows, repo, revision, hashes, limit=96*1024**2):
        self.rows=rows
        self.repository=repo
        self.revision=revision
        self.hashes=hashes
        self.limit=limit
        self.cache=OrderedDict()
        self.size=0
        self.lock=threading.RLock()
        self.shard_reads=threading.Semaphore(1)
        self.key_locks=[threading.Lock() for _ in range(32)]
        self.read_counts={'verified_memory':0,'verified_local':0,'verified_rows':0,'verified_parquet':0}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        return io.BytesIO(self.fetch(int(index)))

    def prepare(self,indices):
        # Original sampling selects all IDs before this transport reads any bytes.
        for i in indices:
            if self.rows[i]['id'] not in self.hashes:
                raise ValueError('Selected speech missing from original archive inventory')

    def viewer(self,row):
        response=requests.get('https://datasets-server.huggingface.co/rows',
            params=dict(dataset=self.repository,config='clean',split=row['viewer_split'],offset=row['viewer_row'],length=1),timeout=(8,15))
        response.raise_for_status()
        item=response.json()['rows'][0]['row']
        url=item['audio'][0]['src']
        link=urlparse(url)
        if item['id']!=row['id'] or link.scheme!='https' or link.hostname!='datasets-server.huggingface.co' or '/--/'+self.revision+'/--/' not in link.path:
            raise ValueError('Pinned original row identity differs')
        response=requests.get(url,timeout=(10,30))
        response.raise_for_status()
        return response.content

    def parquet(self,row):
        # Only one remote row group is decoded at once, including during prefetch.
        with self.shard_reads:
            url=f"https://huggingface.co/datasets/{self.repository}/resolve/{self.revision}/{row['shard']}"
            with fsspec.open(url,block_size=65536,cache_type='readahead') as f:
                part=pq.ParquetFile(f)
                index=row['shard_row']
                for n in range(part.num_row_groups):
                    count=part.metadata.row_group(n).num_rows
                    if index<count:
                        batch=part.read_row_group(n,columns=['id','audio'],use_threads=False)
                        if batch['id'][index].as_py()!=row['id']:
                            raise ValueError('Parquet row identity differs')
                        return batch['audio'][index].as_py()['bytes']
                    index-=count
            raise ValueError('Missing original row')

    def fetch(self,index):
        row=self.rows[index]
        key=row['id']
        sha,nbytes=self.hashes[key]
        with self.key_locks[int(sha[:4],16)%len(self.key_locks)]:
            with self.lock:
                if key in self.cache:
                    self.cache.move_to_end(key)
                    self.read_counts['verified_memory']+=1
                    return self.cache[key]
            local=DATA/'audio_cache'/row['role']/(key+'.flac')
            if local.is_file():
                source='verified_local'
                audio=local.read_bytes()
            else:
                try:
                    audio=self.viewer(row)
                    source='verified_rows'
                except (requests.RequestException,KeyError,IndexError,ValueError):
                    audio=self.parquet(row)
                    source='verified_parquet'
            if len(audio)!=nbytes or hashlib.sha256(audio).hexdigest()!=sha:
                raise ValueError('Original OpenSLR member differs for '+key)
            with self.lock:
                while self.cache and self.size+len(audio)>self.limit:
                    self.size-=len(self.cache.popitem(last=False)[1])
                if len(audio)<=self.limit:
                    self.cache[key]=audio
                    self.size+=len(audio)
                self.read_counts[source]+=1
            return audio


def original_hashes():
    proof=json.loads(ORIGINAL.read_text())
    hashes={}
    for split in proof['subsets']:
        manifest=DATA/f"librispeech_{split['subset']}_files.jsonl"
        if digest(manifest)!=split['manifest_sha256']:
            raise ValueError('Changed original tar inventory')
        with manifest.open() as f:
            for line in f:
                item=json.loads(line)
                path=Path(item['path'])
                if path.suffix=='.flac':
                    if path.stem in hashes:
                        raise ValueError('Repeated original utterance')
                    hashes[path.stem]=(item['sha256'],item['bytes'])
    if len(hashes)!=132553:
        raise ValueError('Incomplete original corpus')
    return hashes


def recovered_datasets(assets):
    hashes=original_hashes()
    train,dev,audit=datasets({**assets,'local_speech_dir':None})
    for ds in [train,dev]:
        old=ds.uttrs
        ds.uttrs=VerifiedSpeech(old.rows,old.repository,old.revision,hashes)
        old.db.close()
    audit['source_storage']='Bounded read-through cache with per-utterance original OpenSLR archive SHA256 and byte count.'
    audit['source_inventory_sha256']=digest(ORIGINAL)
    return train,dev,audit
