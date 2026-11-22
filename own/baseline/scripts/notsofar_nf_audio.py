"""Extract the registered training turns after complete LFS verification of each source file."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from evaluation.io import digest
from scripts.notsofar_close_talk_sources import acquire,DATA
from scripts.notsofar_nf_schedule import ROOT,RATE
from scripts.serial_experiments import save


def main():
    table=ROOT/'catalog.json';records=json.loads(table.read_text())['sources']
    remote={r['path']:r for r in map(json.loads,(DATA/'remote_inventory.jsonl').open())}
    by_file=defaultdict(list)
    for r in records:by_file[r['file']].append(r)
    files=sorted(by_file)
    example=json.loads(gzip.decompress((ROOT/'rounds/0000.json.gz').read_bytes()))[0]
    ids={uid for uid,_ in example['inputs']}
    first={r['file'] for r in records if r['utterance_id'] in ids}
    files.sort(key=lambda f:(f not in first,f))
    (ROOT/'source_receipts').mkdir(exist_ok=True);(ROOT/'solo').mkdir(exist_ok=True)
    def convert(rel):
        published=remote[rel];sha=published['lfs']['oid'];cp=ROOT/'source_receipts'/(sha+'.json')
        if not cp.is_file():
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='nf_wearer_') as t:
                path=Path(t);_,source=acquire(published,path)
                if source['subtype']!='PCM_16':raise ValueError('Unexpected wearer PCM')
                with sf.SoundFile(path/rel) as f:
                    clips={}
                    for r in by_file[rel]:
                        if r['end_sample']>len(f) or r['start_sample']<0 or r['sha256']!=sha:raise ValueError('Invalid original source bounds')
                        f.seek(r['start_sample']);wav=f.read(r['number_of_samples'],dtype='int16')
                        name=ROOT/'solo'/(r['utterance_id']+'.wav')
                        sf.write(name,wav,RATE,subtype='PCM_16')
                        if not np.array_equal(wav,sf.read(name,dtype='int16')[0]):raise ValueError('Source clip changed')
                        clips[r['utterance_id']]=digest(name)
                save(cp,dict(sha256=sha,file=rel,samples=source['samples'],clips=clips))
        proof=json.loads(cp.read_text())
        if proof['file']!=rel or any(digest(ROOT/'solo'/(k+'.wav'))!=h for k,h in proof['clips'].items()):raise ValueError('Changed stored near-field training clip')
        return rel,digest(cp)
    receipts={}
    with ThreadPoolExecutor(3) as workers:
        for i,(f,check) in enumerate(workers.map(convert,files),1):
            receipts[f]=check
            if i==len(first):
                save(ROOT/'first_audio.json',dict(wearer_files=i,corpus_sha256=digest(table),source_receipts={f:receipts[f] for f in sorted(first)}))
            if i%25==0:print(i,'of',len(files),flush=True)
    save(ROOT/'native_audio.json',dict(train_sources=len(records),wearer_files=len(files),samples=sum(r['number_of_samples'] for r in records),
        input_sha256=digest(table),source_receipts=receipts))


if __name__=='__main__':
    main()
