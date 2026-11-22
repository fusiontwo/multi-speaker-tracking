"""Real Qwen2-Audio DIRECT baseline or complete backend-connected RAISE.

Full mode requires authorized original model weights and the GPT-4o-mini API.
It fails preflight if missing, rather than reporting tool absence as DIRECT.
"""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from evaluation.io import digest
from .backends import AudioClip,QwenAudio,SemanticRouter,AuditoryImagination,rms_energy
from .sam_runtime import OffloadedSAMExtractor
from .pipeline import RAISE


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['direct','full'],required=True)
    p.add_argument('--audio-model',required=True);p.add_argument('--fixture',required=True)
    p.add_argument('--prompts',default='baselines/raise/prompts.json');p.add_argument('--output',required=True)
    p.add_argument('--sam-model');p.add_argument('--stable-config');p.add_argument('--stable-checkpoint')
    p.add_argument('--sam-predict-spans',action='store_true');p.add_argument('--sam-reranking-candidates',type=int,default=1)
    p.add_argument('--qwen-gpu-memory',default='13GiB')
    p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
    torch.manual_seed(a.seed);np.random.seed(a.seed);torch.set_num_threads(4)
    prompts=json.loads(Path(a.prompts).read_text())
    if a.mode=='full':
        if a.sam_predict_spans or a.sam_reranking_candidates!=1:
            raise ValueError('This memory-placement adapter validates the original one-candidate/no-predicted-span text path only; additional external ranker/span models require separate integration')
        missing=[]
        if not os.environ.get('OPENAI_API_KEY'):missing.append('OPENAI_API_KEY for original router')
        for key in ('sam_model','stable_config','stable_checkpoint'):
            value=getattr(a,key)
            if not value or not Path(value).exists():missing.append(key)
        for package in ('sam_audio','stable_audio_tools'):
            if importlib.util.find_spec(package) is None:missing.append(package+' environment')
        if missing:raise RuntimeError('Full RAISE preflight failed: '+', '.join(missing))
    fixture=json.loads(Path(a.fixture).read_text());q=fixture['row']
    waveform,rate=sf.read(fixture['audio_path'],dtype='float32',always_2d=True)
    if digest(fixture['audio_path'])!=fixture['audio_sha256']:raise ValueError('Fixture audio hash mismatch')
    audio=AudioClip(waveform,rate)
    llm=QwenAudio(a.audio_model,prompts,keep_loaded=False,gpu_memory=a.qwen_gpu_memory)
    # Every local weight and tokenizer file used is identified; no model substitution.
    model_path=Path(a.audio_model);files=list(model_path.glob('*.safetensors'))+list(model_path.glob('*.json'))
    hashes={x.name:digest(x) for x in sorted(files)}
    if not any(x.endswith('.safetensors') for x in hashes):raise ValueError('No model shards')
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.perf_counter()
    if a.mode=='direct':
        result=dict(answer=llm.answer([audio],q['question'],q['choices']),route='DIRECT',effective_route='DIRECT',
                    status='original_backbone_DIRECT_component; not full RAISE')
    else:
        router=SemanticRouter(prompts['router'])
        generator=AuditoryImagination(a.stable_config,a.stable_checkpoint,seed=a.seed)
        extractor=OffloadedSAMExtractor(a.sam_model)
        system=RAISE(router,llm,generator,extractor,rms_energy,energy_threshold=.01)
        result=system.answer(audio,q['question'],q['choices'])
        result.update(status='paper_based_RAISE_reconstruction; prompts/energy convention differ',
                      router_returned_model=router.returned_model,router_usage=router.last_usage,
                      stable_checkpoint_sha256=digest(a.stable_checkpoint),sam_model_path=a.sam_model,
                      sam_execution=extractor.last_evidence)
    if torch.cuda.is_available():torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    result.update(seed=a.seed,fixture_sha256=digest(a.fixture),fixture_id=q['id'],
        question=q['question'],choices=q['choices'],ground_truth_answer=q['answer'],
        correct=bool(result['answer']['valid'] and result['answer']['text']==q['answer']),
        audio_seconds=len(waveform)/rate,wall_seconds_including_model_load=elapsed,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        model_path=str(model_path),model_file_hashes=hashes,prompts_sha256=digest(a.prompts),
        prompt_provenance=prompts['provenance'],calls=llm.calls,
        transformers=importlib.import_module('transformers').__version__,torch=str(torch.__version__),
        original_dataset='MMAR',fixture_selection=fixture['selection'],dataset_accuracy_claim=False)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('status','fixture_id','answer','correct','wall_seconds_including_model_load')}),flush=True)


if __name__=='__main__':main()
