"""Check the paper model identifier and the local weight path on the same raw ASR processor inputs."""
import hashlib
import json
import sys

import torch
from lhotse import CutSet
from transformers import AutoProcessor
from dixtral_asr_runs import base, root

source=root/'src/dixtral'
sys.path[:0]=[str(source),str(source/'src')]
from data.collators import DataCollator
from data.local_datasets import LhotseLongFormDataset
from txt_norm import get_text_norm

weights=root/'models/dixtral'
processor=AutoProcessor.from_pretrained(weights,trust_remote_code=True)
index={}
for n in (1,2,3):
    pilot=root/'outputs'/('dixtral-asr-lsmix1-probe' if n==1 else f'dixtral-asr-lsmix{n}-cpu-pilot')
    cuts=CutSet.from_file(pilot/'reference.jsonl.gz')
    dataset=LhotseLongFormDataset(cuts,provide_gt_lang=True,global_lang_id='en',
                                  text_norm=get_text_norm('whisper_nsf'),feature_extractor=processor.feature_extractor,
                                  use_ids_as_transcripts=False)
    assert len(dataset)==n
    parts=[]
    for j in range(0,n,2):
        rows=[dataset[k] for k in range(j,min(j+2,n))]
        batches=[]
        for model in ['mistralai/Voxtral-Mini-3B-2507',str(weights)]:
            collate=DataCollator(processor=processor,model_id=model,max_length=4000,prep_for_generate=True,num_soft_prompts=0)
            batches.append(collate(rows))
        official, local=batches
        assert official.keys()==local.keys() and all(torch.equal(t,local[k]) for k,t in official.items())
        parts.append({k:dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest())
                      for k,t in official.items()})
    index[str(n)]=parts
out=base/'evidence/inputs/dixtral-asr-input-parity.json'
out.write_text(json.dumps(index,indent=2)+'\n')
print('Native and local identifiers yield identical inputs across',sum(map(len,index.values())),'batches')
