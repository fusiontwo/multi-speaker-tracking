"""Full MMAR Qwen2-Audio DIRECT component, with a ground-truth-free run plan.

Reconstructed fixed prompt; this is NOT the full RAISE pipeline. Grading is a
separate program. No answers, reasoning, cues, or categories enter inference.
"""
import argparse
import importlib
import json
from pathlib import Path
import random
import time
import numpy as np
import soundfile as sf
from evaluation.io import digest, read_jsonl, write_jsonl

ROOT = Path('results/metrics/mmar_direct_full')
PLAN_FIELDS = {'id', 'audio_path', 'audio_sha256', 'question', 'choices', 'duration_seconds'}


def inference_rows(metadata, manifest):
    audio = {row['id']: row for row in manifest}
    if len(audio) != len(manifest) or len({x['id'] for x in metadata}) != len(metadata):
        raise ValueError('Duplicate source ID')
    if set(audio) != {x['id'] for x in metadata}:
        raise ValueError('Audio/annotation ID sets differ')
    rows = []
    for item in metadata:
        recording = audio[item['id']]
        if not 0 < recording['duration_seconds']:
            raise ValueError('Invalid audio duration')
        rows.append(dict(id=item['id'], audio_path=recording['audio_path'],
            audio_sha256=recording['sha256'], question=item['question'],
            choices=item['choices'], duration_seconds=recording['duration_seconds']))
    return rows


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial'); tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def prepare():
    if (ROOT/'protocol.json').exists():
        raise ValueError('Frozen protocol already exists')
    metadata = read_jsonl('docs/sources/mmar/MMAR-meta.jsonl')
    manifest = read_jsonl('data_external/mmar/audio_manifest.jsonl')
    rows = inference_rows(metadata, manifest)
    if len(rows) != 1000:
        raise ValueError('Original benchmark requires all 1,000 items')
    smoke = json.loads(Path('results/logs/raise_direct_smoke.json').read_text())
    model = Path(smoke['model_path'])
    hashes = {name: digest(model/name) for name in smoke['model_file_hashes']}
    if hashes != smoke['model_file_hashes']:
        raise ValueError('Original Qwen checkpoint changed')
    write_jsonl(ROOT/'inference_plan.jsonl', rows)
    atomic_json(ROOT/'protocol.json', dict(
        status='Full MMAR DIRECT backbone evaluation; not full RAISE', seed=2026,
        sample_count=len(rows), prepared_timestamp_ns=time.time_ns(),
        plan_sha256=digest(ROOT/'inference_plan.jsonl'),
        metadata_sha256=digest('docs/sources/mmar/MMAR-meta.jsonl'),
        audio_manifest_sha256=digest('data_external/mmar/audio_manifest.jsonl'),
        archive_provenance_sha256=digest('data_external/mmar/provenance.json'),
        model_path=str(model), model_file_hashes=hashes,
        prompt_path='baselines/raise/prompts.json', prompts_sha256=digest('baselines/raise/prompts.json'),
        prompt_provenance=smoke['prompt_provenance'],
        backend_sha256=digest('baselines/raise/backends.py'), code_sha256=digest(__file__),
        max_new_tokens=32, do_sample=False, invalid_answer_policy='Count as incorrect; retain raw output',
        cpu_memory='36GiB', gpu_memory='13GiB',
        audio_policy='Official fixed 30-second frontend: arithmetic mono mean, polyphase resample to 16 kHz, explicit first 480000 samples; no hidden crop',
        long_audio_policy='prefix_30s_matches_official_processor_default; RAISE long-clip policy unpublished',
        long_audio_count=sum(r['duration_seconds']>30 for r in rows),
        previously_exposed_debug_id=smoke['fixture_id'],
        split_note='Original public 1,000-item evaluation set; no thresholds or prompt tuning on these results. One prior debug fixture is explicitly identified.'))
    print(json.dumps(dict(prepared=len(rows), protocol_sha256=digest(ROOT/'protocol.json'))), flush=True)


def run():
    import torch
    import transformers
    protocol = json.loads((ROOT/'protocol.json').read_text())
    for path, expected in [('baselines/raise/backends.py', protocol['backend_sha256']),
                           (__file__, protocol['code_sha256']),
                           (protocol['prompt_path'], protocol['prompts_sha256']),
                           (ROOT/'inference_plan.jsonl', protocol['plan_sha256'])]:
        if digest(path) != expected:
            raise ValueError('Frozen source or plan changed: '+str(path))
    # The run path does not load ground truth or metadata; only the redacted plan.
    rows = read_jsonl(ROOT/'inference_plan.jsonl')
    if any(set(row) != PLAN_FIELDS for row in rows):
        raise ValueError('Unexpected inference-plan field')
    if len(rows) != protocol['sample_count']:
        raise ValueError('Incomplete inference plan')
    for name, expected in protocol['model_file_hashes'].items():
        if digest(Path(protocol['model_path'])/name) != expected:
            raise ValueError('Checkpoint changed')
    ph = digest(ROOT/'protocol.json')
    backends = importlib.import_module('baselines.raise.backends')
    random.seed(protocol['seed']); np.random.seed(protocol['seed']); torch.manual_seed(protocol['seed'])
    torch.set_num_threads(4)
    llm = backends.QwenAudio(protocol['model_path'], json.loads(Path(protocol['prompt_path']).read_text()),
        keep_loaded=True, gpu_memory=protocol['gpu_memory'], cpu_memory=protocol['cpu_memory'])
    torch.cuda.synchronize(); start = time.perf_counter(); llm._load(); torch.cuda.synchronize()
    load_seconds = time.perf_counter()-start
    execution = dict(timestamp_ns=time.time_ns(), model_load_seconds=load_seconds,
        torch=torch.__version__, transformers=transformers.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), protocol_sha256=ph,
        cpu_threads=4, device_map={k:str(v) for k,v in llm.model.hf_device_map.items()})
    atomic_json(ROOT/f'execution_{execution["timestamp_ns"]}.json', execution)
    wall = time.perf_counter(); completed = []
    for index, row in enumerate(rows):
        path = ROOT/'predictions'/f'{index:04d}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result['id'] != row['id'] or result['protocol_sha256'] != ph:
                raise ValueError('Existing prediction provenance mismatch')
        else:
            if digest(row['audio_path']) != row['audio_sha256']:
                raise ValueError('Audio changed')
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); before = time.perf_counter()
            try:
                audio, rate = sf.read(row['audio_path'], dtype='float32', always_2d=True)
                mono = backends.AudioClip(audio, rate).mono(16000)
                retained = mono[:480000]
                output = llm.answer([backends.AudioClip(retained, 16000)], row['question'], row['choices'])
                torch.cuda.synchronize()
                result = dict(id=row['id'], index=index, answer=output, protocol_sha256=ph,
                    audio_sha256=row['audio_sha256'], duration_seconds=len(audio)/rate,
                    resampled_input_samples=len(mono), retained_samples=len(retained),
                    truncated_samples=max(0,len(mono)-len(retained)), retained_sample_rate=16000,
                    warm_end_to_end_seconds=time.perf_counter()-before,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    timestamp_ns=time.time_ns(), call=llm.calls.pop(), execution_timestamp_ns=execution['timestamp_ns'])
                atomic_json(path, result)
            except Exception as error:
                atomic_json(ROOT/'last_error.json', dict(index=index,id=row['id'],
                    exception=repr(error),protocol_sha256=ph,timestamp_ns=time.time_ns()))
                raise
        completed.append(result)
        if (index+1)%25==0:
            print(json.dumps(dict(completed=index+1,total=len(rows),
                wall_seconds_this_execution=time.perf_counter()-wall)), flush=True)
    write_jsonl(ROOT/'predictions.jsonl', completed)
    atomic_json(ROOT/'completion.json', dict(items=len(completed),protocol_sha256=ph,
        predictions_sha256=digest(ROOT/'predictions.jsonl'), completed_timestamp_ns=time.time_ns(),
        execution_wall_seconds=time.perf_counter()-wall,model_load_seconds_this_execution=load_seconds,
        warm_seconds=sum(x['warm_end_to_end_seconds'] for x in completed),
        total_audio_seconds=sum(x['duration_seconds'] for x in completed),
        invalid_answers=sum(not x['answer']['valid'] for x in completed),
        peak_gpu_allocated_bytes=max(x['peak_gpu_allocated_bytes'] for x in completed)))
    llm.unload()
    print((ROOT/'completion.json').read_text(), flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','run']); args=parser.parse_args()
    if args.stage=='prepare': prepare()
    else: run()


if __name__=='__main__': main()
