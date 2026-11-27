"""Run a published ASR evaluation loader on the same audio with two different reference texts."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml
from lhotse import CutSet
from transformers import AutoProcessor


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    src,root,manifest,trace,dest=map(Path,sys.argv[1:6])
    old=sys.argv[6]=='checkpoint'
    sys.path[:0]=[str(src),str(src/'src')]
    from txt_norm import get_text_norm
    if old:
        from voxtral.dataset import LhotseLongFormDataset_1 as Dataset
        from voxtral.collator import DataCollator
    else:
        from data.local_datasets import LhotseLongFormDataset as Dataset
        from data.collators import DataCollator
    processor=AutoProcessor.from_pretrained(root/'models/dixtral',local_files_only=True)
    default=yaml.safe_load((src/'configs/base.yaml').read_bytes())
    config=yaml.safe_load((src/'configs/train_voxtral/base.yaml').read_bytes()) if old else default
    norm=get_text_norm(config['data']['eval_text_norm'])
    cuts=CutSet.from_file(manifest).to_eager()
    changed=cuts.map(lambda c:c.map_supervisions(lambda s:s.transform_text(lambda _: 'the reference control')))
    collator=(DataCollator(processor,4000) if old else
              DataCollator(processor,4000,'mistralai/Voxtral-Mini-3B-2507',prep_for_generate=True,
                           num_soft_prompts=default['model']['num_soft_prompts'],
                           spec_aug_prob=0.0))
    batches=[]
    report={}
    for label,roster in [('original',cuts),('control',changed)]:
        dataset=Dataset(roster,text_norm=norm,feature_extractor=processor.feature_extractor,
                        use_timestamps=False,use_ids_as_transcripts=False,global_lang_id='en')
        assert len(dataset)==2
        items=[dataset[i] for i in range(2)]
        batch=collator(items)
        batches.append(batch)
        references=[s['transcript'] for s in items]
        report[label]=dict(transcripts=references,fields={k:digest(v) for k,v in batch.items() if isinstance(v,torch.Tensor)},
                           token_shape=list(batch['input_ids'].shape))
        if old and label=='original':
            from utils.evaluation import get_metrics
            script=src/'src/train_voxtral.py'
            node,=[n for n in ast.parse(script.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='compute_metrics']
            import os,re
            from typing import Dict
            scope=dict(os=os,re=re,Dict=Dict,pd=pd,get_metrics=get_metrics)
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(script),'exec'),scope)
            with tempfile.TemporaryDirectory() as result, np.load(trace,allow_pickle=False) as raw:
                tokens=np.stack([raw[str(i)] for i in range(2)])
                values=scope['compute_metrics'](result,norm,processor.tokenizer,
                    SimpleNamespace(predictions=tokens.copy(),label_ids=batch['labels'].numpy().copy()))
                scored=pd.read_csv(Path(result)/'predictions.csv',keep_default_na=False)
                report['historical_replay_on_release_tokens']=dict(words=scored.to_dict('records'),
                    errors={k:v for k,v in values.items() if k in ('wer','cer','hits','insertions','deletions','substitutions')})
    original,altered=batches
    for k in ('input_features','stno_mask'):
        assert torch.equal(original[k],altered[k]),k
    assert not torch.equal(original['labels'],altered['labels'])
    assert torch.equal(original['input_ids'],altered['input_ids'])!=old
    for i,row in enumerate(original['labels']):
        if old:
            valid=row!=-100
            assert original['input_ids'][i,valid].equal(row[valid])
    report['nonmasked_reference_tokens']=[int((row!=-100).sum()) for row in original['labels']]
    report['generation_ids_changed_with_reference']=not torch.equal(original['input_ids'],altered['input_ids'])
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
