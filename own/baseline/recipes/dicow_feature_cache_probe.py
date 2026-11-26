"""Compare ordered official evaluation samples and collated model inputs with and without feature reuse."""
import hashlib
import json
from pathlib import Path
import time
import sys

from dicow_cached_eval import install

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source=root/'src/ts-asr'
sys.path[:0]=[str(source/'src'),str(source)]
from data.local_datasets import LhotseLongFormDataset,load_cutsets
from data.collators import DataCollator
from utils.general import create_lower_uppercase_mapping
from lhotse import CutSet
import torch
from transformers import WhisperFeatureExtractor,WhisperTokenizerFast


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def inspect(cuts,fe,tokenizer):
    class CountCalls:
        calls=0

        def __getattr__(self,name):
            return getattr(fe,name)

        def __call__(self,*args,**kwargs):
            self.calls+=1
            return fe(*args,**kwargs)

    frontend=CountCalls()
    dataset=LhotseLongFormDataset(CutSet.from_cuts(cuts),feature_extractor=frontend,global_lang_id='en',provide_gt_lang=True)
    collate=DataCollator(fe,tokenizer,json.loads((root/'models/dicow/config.json').read_bytes())['decoder_start_token_id'],445)
    items,reports,batches=[],[],[]
    start=time.perf_counter()
    for idx in range(len(dataset)):
        sample=dataset[idx]
        items.append(sample)
        reports.append({k:tensor_sha(v) if isinstance(v,torch.Tensor) else v for k,v in sample.items()})
        if len(items)==2 or idx+1==len(dataset):
            batch=collate(items)
            batches.append({k:tensor_sha(v) if isinstance(v,torch.Tensor) else v for k,v in batch.items()})
            items=[]
    return dict(seconds=time.perf_counter()-start,frontend_calls=frontend.calls,samples=reports,batches=batches)


def main():
    models=root/'models/dicow'
    fe=WhisperFeatureExtractor.from_pretrained(models,local_files_only=True)
    tokenizer=WhisperTokenizerFast.from_pretrained(models,predict_timestamps=True,local_files_only=True)
    tokenizer.set_prefix_tokens(predict_timestamps=True,task='transcribe',language='en')
    create_lower_uppercase_mapping(tokenizer)
    paths=[root/'data/manifests/ami/pilot.jsonl.gz']+[root/'data/manifests/librispeechmix'/f'librispeechmix_cutset_test-clean-{n}mix.jsonl.gz' for n in (1,2,3)]
    inputs=[]
    for path in paths:
        reader,=load_cutsets([str(path)],False)
        cuts=list(reader.subset(first=1 if path==paths[0] else 2))
        inputs.append((path,cuts))
    baseline=[inspect(cuts,fe,tokenizer) for _,cuts in inputs]
    install()
    summary=[]
    for (path,cuts),ref in zip(inputs,baseline,strict=True):
        cached=inspect(cuts,fe,tokenizer)
        assert ref['samples']==cached['samples'] and ref['batches']==cached['batches']
        assert cached['frontend_calls']==len(cuts) and ref['frontend_calls']==len(ref['samples'])
        summary.append(dict(manifest=path.name,manifest_sha256=sha(path),cuts=[c.id for c in cuts],
                            uncached_seconds=ref['seconds'],cached_seconds=cached['seconds'],
                            uncached_calls=ref['frontend_calls'],cached_calls=cached['frontend_calls'],
                            samples=ref['samples'],collated=ref['batches']))
    doc=dict(source_sha256=sha(source/'src/data/local_datasets.py'),checkpoint_frontend_sha256=sha(models/'preprocessor_config.json'),
             cache_code_sha256=sha(base/'recipes/dicow_cached_eval.py'),dither=fe.dither,environment=sys.executable,
             rows=summary,scope='Identical input tensors for the official model. Timings cover input preparation and tensor hashing only.')
    (base/'evidence/inputs/dicow-feature-cache-inputs.json').write_text(json.dumps(doc,indent=2)+'\n')
    print([(r['manifest'],len(r['samples']),r['uncached_seconds'],r['cached_seconds']) for r in summary])


if __name__=='__main__':
    main()
