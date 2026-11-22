"""Original Qwen target description -> SAM large -> energy gate -> Qwen QA.

EXTRACT is explicitly requested to test this component path. No substitute
semantic router, answer key or accuracy claim is used. All output and failures
are retained. Acquisition must be complete before running this script.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest,read_jsonl
from .backends import AudioClip,QwenAudio,rms_energy
from .sam_runtime import OffloadedSAMExtractor


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='results/metrics/raise_extraction_validation')
    p.add_argument('--sam-path',default='/dev/shm/multispeaker_raise/sam_audio_large')
    p.add_argument('--gpu-memory',default='6GiB')
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(2026);np.random.seed(2026)
    torch.backends.cuda.matmul.allow_tf32=False
    acquisition=json.loads(Path('results/logs/raise_sam_audio_acquisition.json').read_text())
    if digest(Path(a.sam_path)/'checkpoint.pt')!=acquisition['sha256']:
        raise ValueError('Checkpoint changed after authorized acquisition')
    candidates=read_jsonl('results/metrics/mmar_direct_full/inference_plan.jsonl')
    row=next(r for r in candidates if 'producing' in r['question'].lower())
    if set(row)!={'id','audio_path','audio_sha256','question','choices','duration_seconds'}:
        raise ValueError('Unexpected answer-bearing inference field')
    if row['duration_seconds']>30 or digest(row['audio_path'])!=row['audio_sha256']:
        raise ValueError('Fixture audio contract changed')
    original_protocol=json.loads(Path('results/metrics/mmar_direct_full/protocol.json').read_text())
    model_path=Path(original_protocol['model_path'])
    for name,expected in original_protocol['model_file_hashes'].items():
        if digest(model_path/name)!=expected:
            raise ValueError('Original Qwen checkpoint changed')
    prompts=json.loads(Path('baselines/raise/prompts.json').read_text())
    protocol=dict(requested_branch='EXTRACT',router_evaluated=False,full_RAISE=False,seed=2026,
        selection='First published inference-plan question containing producing; same disclosed integration fixture as IMAGINE',
        inference_input=row,answer_keys_read=False,prior_exposure='DIRECT and IMAGINE component fixture already executed; not untouched test data',
        sam_acquisition=acquisition,qwen_model_path=str(model_path),qwen_hashes=original_protocol['model_file_hashes'],
        source_hashes={s:digest(s) for s in ['baselines/raise/validate_extraction.py','baselines/raise/sam_runtime.py','baselines/raise/backends.py','baselines/raise/prompts.json']},
        gpu_memory=a.gpu_memory,sam_predict_spans=False,sam_reranking_candidates=1,energy_convention='RMS, threshold 0.01; original energy formula not published')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    waveform,rate=sf.read(row['audio_path'],dtype='float32',always_2d=True)
    audio=AudioClip(waveform,rate)
    llm=QwenAudio(model_path,prompts,gpu_memory=a.gpu_memory)
    extractor=OffloadedSAMExtractor(a.sam_path,verify_transformer=True)
    stages=[]
    def call(name,fn,*args):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
        try:
            return fn(*args)
        finally:
            torch.cuda.synchronize()
            stages.append(dict(stage=name,seconds_including_model_load=time.perf_counter()-begin,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
            (out/'stages.json').write_text(json.dumps(stages,indent=2))
            (out/'qwen_calls.json').write_text(json.dumps(llm.calls,indent=2))
    description=call('target_description',llm.describe_target,audio,row['question'],row['choices'])
    (out/'description.txt').write_text(description)
    extracted=call('original_SAM_large_extraction',extractor,audio,description)
    sf.write(out/'target.wav',extracted.samples,extracted.sample_rate,subtype='FLOAT')
    sf.write(out/'residual.wav',extractor.last_residual.samples,extracted.sample_rate,subtype='FLOAT')
    (out/'sam_execution.json').write_text(json.dumps(extractor.last_evidence,indent=2))
    energy=rms_energy(extracted)
    effective='EXTRACT' if energy>=.01 else 'DIRECT'
    evidence=[extracted] if effective=='EXTRACT' else [audio]
    answer=call('contextual_inference',llm.answer,evidence,row['question'],row['choices'])
    native=audio.mono(extracted.sample_rate)
    reconstructed=extracted.samples[:len(native)]+extractor.last_residual.samples[:len(native)]
    consistency=float(np.linalg.norm(native-reconstructed)/max(np.linalg.norm(native),1e-12))
    result=dict(status='completed_explicit_EXTRACT_component_validation',requested_branch='EXTRACT',
        effective_branch=effective,fallback_reason=None if effective=='EXTRACT' else 'RMS below 0.01',
        id=row['id'],answer=answer,extracted_rms=energy,
        mixture_sum_relative_residual=consistency,
        consistency_scope='Measured mixture consistency only; no clean reference or extraction correctness claim',
        output_samples=len(extracted.samples),sample_rate=extracted.sample_rate,
        stages=stages,full_RAISE=False,router_evaluated=False,dataset_accuracy=None,
        semantic_quality_measured=False,protocol_sha256=digest(out/'protocol.json'),
        output_hashes={name:digest(out/name) for name in ['target.wav','residual.wav','sam_execution.json','description.txt','qwen_calls.json']},
        cost_limitation='CPU offload plus possibly concurrent training; not paper hardware or an isolated efficiency benchmark')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
