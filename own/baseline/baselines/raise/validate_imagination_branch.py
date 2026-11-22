"""Original Qwen + candidate validation + actual Stable Audio + joint inference.

The IMAGINE branch is requested explicitly for this component validation. No
semantic router or full-RAISE benchmark is claimed, and no substitute router is
used. Answer keys are absent from the inference plan and execution path.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest, read_jsonl
from .backends import AudioClip, AuditoryImagination, QwenAudio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',default='results/metrics/raise_imagination_branch')
    parser.add_argument('--gpu-memory',default='6GiB')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    # Text-only, fixed selection rule, before any branch inference or grading.
    candidates = read_jsonl('results/metrics/mmar_direct_full/inference_plan.jsonl')
    row = next(r for r in candidates if 'producing' in r['question'].lower())
    if set(row) != {'id','audio_path','audio_sha256','question','choices','duration_seconds'}:
        raise ValueError('Unexpected answer-bearing inference field')
    protocol = json.loads(Path('results/metrics/mmar_direct_full/protocol.json').read_text())
    model_path = Path(protocol['model_path'])
    for name, expected in protocol['model_file_hashes'].items():
        if digest(model_path/name) != expected:
            raise ValueError('Original Qwen checkpoint changed')
    if digest(row['audio_path']) != row['audio_sha256']:
        raise ValueError('Input audio changed')
    prompts = json.loads(Path('baselines/raise/prompts.json').read_text())
    preflight = dict(status='explicit_IMAGINE_branch_validation',selection='first published MMAR plan question containing producing',
        inference_input=row,model_path=str(model_path),model_file_hashes=protocol['model_file_hashes'],
        prompts_sha256=digest('baselines/raise/prompts.json'),backend_sha256=digest('baselines/raise/backends.py'),
        script_sha256=digest(__file__),gpu_memory=args.gpu_memory,cpu_memory='36GiB',seed=2026,
        stable_checkpoint_sha256=json.loads(Path('results/logs/raise_stable_audio_acquisition.json').read_text())['sha256'],
        full_RAISE=False,router_evaluated=False,prior_exposure='DIRECT outputs already evaluated; this is a software integration fixture, not untouched test validation')
    (out/'protocol.json').write_text(json.dumps(preflight,indent=2))
    llm = QwenAudio(model_path,prompts,keep_loaded=False,gpu_memory=args.gpu_memory)
    generator = AuditoryImagination('checkpoints/stable_audio_config/model_config.json',
        '/dev/shm/multispeaker_raise/stable_audio/model.safetensors',seed=2026)
    audio, rate = sf.read(row['audio_path'],dtype='float32',always_2d=True)
    original = AudioClip(audio,rate)
    if row['duration_seconds'] > 30:
        raise ValueError('This component fixture must not require a crop')
    trace = []
    def call(stage, function, *values, **kwargs):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        try:
            return function(*values,**kwargs)
        finally:
            torch.cuda.synchronize()
            trace.append(dict(stage=stage,seconds_including_model_load=time.perf_counter()-begin,
                              peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
            (out/'stages.json').write_text(json.dumps(trace,indent=2))
            (out/'qwen_calls.json').write_text(json.dumps(llm.calls,indent=2))
    reason = None
    references = []
    try:
        descriptions = call('candidate_validation',llm.validate_candidates,original,row['question'],row['choices'])
        (out/'candidate_prompts.json').write_text(json.dumps(descriptions,indent=2))
        if len(descriptions)!=len(row['choices']) or any(x is None or x=='NONE' for x in descriptions):
            raise ValueError('Candidate maps to NONE')
        for index,description in enumerate(descriptions):
            clip = call('auditory_imagination_'+str(index),generator,description,steps=50,guidance=7.,duration=5.)
            if np.asarray(clip).size==0 or not np.isfinite(clip).all():
                raise ValueError('Invalid synthesis')
            sf.write(out/f'reference_{index}.wav',clip.samples,clip.sample_rate,subtype='FLOAT')
            references.append(clip)
    except Exception as error:
        reason = type(error).__name__+': '+str(error)
    effective = 'IMAGINE' if reason is None else 'DIRECT'
    evidence = [original]+references if reason is None else [original]
    answer = call('contextual_inference',llm.answer,evidence,row['question'],row['choices'])
    result = dict(status='completed_explicit_branch_component_validation',requested_branch='IMAGINE',
        effective_branch=effective,fallback_reason=reason,generated_references=len(references),
        id=row['id'],answer=answer,stages=trace,reference_hashes={p.name:digest(p) for p in out.glob('reference_*.wav')},
        full_RAISE=False,router_evaluated=False,dataset_accuracy=None,
        cost_limitation='CPU offload and concurrent training disclosed; not an uncontended paper efficiency benchmark',
        protocol_sha256=digest(out/'protocol.json'))
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
