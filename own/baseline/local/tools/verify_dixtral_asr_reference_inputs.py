"""Check whether held-out reference text can change released Dixtral ASR generation inputs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import torch
from lhotse import CutSet
from transformers import AutoProcessor

from dixtral_asr_runs import base, root, sha

src=root/'src/dixtral'
sys.path[:0]=[str(src),str(src/'src')]
from data.collators import DataCollator
from data.local_datasets import LhotseLongFormDataset
from txt_norm import get_text_norm

proofs=base/'evidence/inputs'


def digest(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def build(args):
    spec=json.loads((proofs/'dixtral-asr-protocol.json').read_bytes())['table_3']['LibriSpeechMix 1 speaker']
    manifest=root/'data/manifests'/spec['manifest']
    assert sha(manifest)==spec['cutset_sha256']
    locked=json.loads((proofs/'librispeech-test-clean.json').read_bytes())['files']
    cuts=CutSet.from_file(manifest).to_eager()
    assert len(cuts)==2620
    changed=cuts.map(lambda c:c.map_supervisions(lambda s:s.transform_text(lambda _:'the reference control')))
    processor=AutoProcessor.from_pretrained(root/'models/dixtral',local_files_only=True)
    collator=DataCollator(processor,4000,str(root/'models/dixtral'),num_soft_prompts=0,prep_for_generate=True)
    datasets=[LhotseLongFormDataset(c,provide_gt_lang=True,global_lang_id='en',text_norm=get_text_norm('whisper_nsf'),
                                    feature_extractor=processor.feature_extractor,use_ids_as_transcripts=False)
              for c in (cuts,changed)]
    total=2 if args.pilot else len(cuts)
    assert all(len(x)==len(cuts) for x in datasets)
    work=root/'outputs/dixtral-asr-reference-control'
    work.mkdir(exist_ok=True)
    parameter=dict(source=json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit'],
                   manifest_sha256=sha(manifest),tekken_sha256=sha(root/'models/dixtral/tekken.json'),
                   torch=torch.__version__,substitute='the reference control')
    with (work/'control.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        indexed={}
        for start in range(0,total,2):
            path=work/f'batch-{start:04d}.json'
            files=[Path(cuts[i].recording.sources[0].source) for i in (start,start+1)]
            actual={p.stem:sha(p) for p in files}
            assert all(actual[p.stem]==locked[str(p.relative_to(root/'data/libri-verified'))] for p in files)
            if path.exists():
                data=json.loads(path.read_bytes())
                assert data['audio']==actual and data['start']==start and data['parameters']==parameter
                assert data['labels'][0]!=data['labels'][1] and 'input_ids' in data['unchanged']
            else:
                original,control=[collator([d[start],d[start+1]]) for d in datasets]
                assert original.keys()==control.keys()
                assert not torch.equal(original['labels'],control['labels'])
                for k in original.keys()-{'labels'}:
                    assert torch.equal(original[k],control[k]),(start,k)
                data=dict(start=start,parameters=parameter,audio=actual,labels=[digest(b['labels']) for b in (original,control)],
                          unchanged={k:digest(original[k]) for k in sorted(original.keys()-{'labels'})})
                temp=path.with_suffix('.pending')
                temp.write_text(json.dumps(data,sort_keys=True)+'\n')
                temp.replace(path)
            indexed[path.name]=sha(path)
        result=dict(parameters=parameter,recordings=total,native_batches=len(indexed),batches=indexed,
                    scope='Read original FLAC and replace only reference words. Compare every released collator field on each original two-recording batch. Input validation only.')
        out=proofs/('dixtral-asr-reference-inputs-'+('pilot' if args.pilot else 'full')+'.json')
        if out.exists():assert json.loads(out.read_bytes())==result
        else:
            temp=out.with_suffix('.pending')
            temp.write_text(json.dumps(result,indent=2)+'\n')
            temp.replace(out)
        print(total,len(indexed),'verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    build(parser.parse_args())
