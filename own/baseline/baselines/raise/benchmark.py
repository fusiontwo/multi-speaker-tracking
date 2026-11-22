"""Frozen full RAISE benchmark execution, with resumable per-question stages.

prepare/run/score are separate commands. Only score opens answer annotations.
An explicit component profile can exercise a branch without claiming GPT routing.
Exact author prompts and SAM/energy settings remain unavailable; the protocol
records the same disclosed reconstruction choices as the previous components.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import time

from evaluation.io import digest, read_jsonl, write_jsonl
from .durable import StageStore, atomic_json, fingerprint, route_workflow

DATASETS = {
    'mmar': ('results/metrics/mmar_direct_full', 'docs/sources/mmar/MMAR-meta.jsonl',
             'docs/sources/mmar/evaluation.py'),
    'mmau': ('results/metrics/mmau_direct_full', 'data_external/mmau/metadata.jsonl',
             'docs/sources/mmau/evaluation.py'),
}
PLAN_FIELDS = {'id', 'audio_path', 'audio_sha256', 'question', 'choices', 'duration_seconds'}
SOURCES = ['baselines/raise/benchmark.py', 'baselines/raise/durable.py',
           'baselines/raise/structured_candidates.py',
           'baselines/raise/backends.py', 'baselines/raise/sam_runtime.py',
           'baselines/raise/prompts.json']


def validate_plan(rows):
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate inference IDs')
    for r in rows:
        if set(r) != PLAN_FIELDS:
            raise ValueError('Inference plan has unexpected or answer-bearing fields')
        # Four published MMAR items include an empty option. Preserve the exact
        # option sequence; deleting it would change labels and model inputs.
        if not 2 <= len(r['choices']) <= 26 or not all(isinstance(c, str) for c in r['choices']):
            raise ValueError('Invalid choices')


def prepare(args):
    out = Path(args.output)
    if out.exists():
        raise FileExistsError('New protocol directory required; never overwrite a run')
    base, metadata, scorer = DATASETS[args.dataset]
    original = json.loads((Path(base)/'protocol.json').read_text())
    if digest(Path(base)/'inference_plan.jsonl') != original['plan_sha256']:
        raise ValueError('Original redacted plan changed')
    rows = read_jsonl(Path(base)/'inference_plan.jsonl')
    validate_plan(rows)
    if len(rows) != 1000:
        raise ValueError('Full public cohort must contain 1000 questions')
    selection = 'all 1000 original redacted-plan items, original order'
    if args.component_route:
        if args.component_count < 1:
            raise ValueError('Positive component count required')
        # This selection reads question text only, never prior answers or grades.
        keyword='producing' if args.component_selection=='prior_producing_fixture' else 'sound'
        rows = [r for r in rows if keyword in r['question'].lower() and r['duration_seconds'] <= 30]
        rows = rows[:args.component_count]
        if len(rows) != args.component_count:
            raise ValueError('Insufficient eligible component fixtures')
        selection = f'first {args.component_count} original-plan questions containing {keyword}, duration <=30s'
    stable = json.loads(Path('results/logs/raise_stable_audio_acquisition.json').read_text())
    sam = json.loads(Path('results/metrics/raise_extraction_validation/protocol.json').read_text())['sam_acquisition']
    assets = {str(Path(original['model_path'])/k):v for k,v in original['model_file_hashes'].items()}
    assets.update({stable['path']:stable['sha256'], sam['path']:sam['sha256'],
                   sam['config']:sam['config_sha256']})
    stable_config = 'checkpoints/stable_audio_config/model_config.json'
    assets[stable_config] = digest(stable_config)
    # Model dependencies already verified by the real generator/extractor checks.
    for p in ['results/metrics/raise_imagination_validation/summary.json',
              'results/metrics/raise_extraction_validation/summary.json']:
        if not Path(p).exists():
            raise ValueError('Original backend component evidence missing')
    out.mkdir(parents=True)
    write_jsonl(out/'inference_plan.jsonl', rows)
    protocol = dict(dataset=args.dataset, sample_count=len(rows), seed=2026,
        prepared_unix_ns=time.time_ns(), profile='explicit_branch_component' if args.component_route else 'full_agent_reconstruction',
        component_route=args.component_route, selection=selection,
        candidate_format_profile=args.candidate_format,
        published_empty_options=sum(not c for r in rows for c in r['choices']),
        plan_sha256=digest(out/'inference_plan.jsonl'), metadata_path=metadata,
        metadata_sha256=original['metadata_sha256'], scorer_path=scorer, scorer_sha256=digest(scorer),
        parent_protocol_sha256=digest(Path(base)/'protocol.json'),
        source_hashes={p:digest(p) for p in SOURCES}, asset_hashes=assets,
        qwen_path=original['model_path'], qwen_gpu_memory=args.qwen_gpu_memory, qwen_cpu_memory='36GiB',
        stable_path=stable['path'], stable_config=stable_config, stable_revision=stable['revision'],
        sam_path=str(Path(sam['path']).parent), sam_revision=sam['revision'],
        router='gpt-4o-mini', router_temperature=0, generator_steps=50, generator_cfg=7., generator_seconds=5.,
        sam_predict_spans=False, sam_reranking_candidates=1, energy_definition='RMS, unconfirmed original convention',
        energy_threshold=.01, audio_policy='mono mean, common polyphase 16kHz, explicit first30s as prior frozen Qwen frontend',
        extraction_output_policy='Save full original SAM output; remove only measured codec tail padding before Qwen',
        prompt_provenance='Reconstructed, no original author prompt claim',
        invalid_answer_policy='strict invalid option is incorrect; unchanged author scorer also reported',
        failure_policy='runtime/network/OOM/nonfinite failures stop; only semantic/format rejection or finite low energy falls back',
        resume_policy='hash-verified successful stages reused; incomplete stages retried with attempts preserved',
        cost_scope='actual stage attempts including model loads and produced-waveform writes; shared preflight/source reads, scoring and receipt serialization are separate overhead, not included in stage totals; no end-to-end RTF claim',
        prior_exposure='DIRECT cohort outcomes already analyzed; no claim of newly untouched benchmark',
        original_paper_reproduction=False)
    atomic_json(out/'protocol.json', protocol)
    print(json.dumps(dict(status='prepared_only', items=len(rows), profile=protocol['profile'])))


def verify_inputs(out):
    protocol = json.loads((out/'protocol.json').read_text())
    for path, expected in protocol['source_hashes'].items():
        if digest(path) != expected:
            raise ValueError('Frozen source changed: '+path)
    if digest(out/'inference_plan.jsonl') != protocol['plan_sha256']:
        raise ValueError('Frozen inference plan changed')
    rows = read_jsonl(out/'inference_plan.jsonl'); validate_plan(rows)
    if len(rows) != protocol['sample_count']:
        raise ValueError('Incomplete cohort')
    return protocol, rows


def preflight(out):
    protocol, rows = verify_inputs(out)
    failures = []
    credential_present = bool(os.environ.get('OPENAI_API_KEY'))
    if not protocol['component_route'] and not credential_present:
        failures.append('OPENAI_API_KEY absent; original GPT router cannot execute')
    missing = [p for p in protocol['asset_hashes'] if not Path(p).is_file()]
    failures += ['Missing original asset: '+p for p in missing]
    # Hash all available original weights even when credentials are absent.
    for path, expected in protocol['asset_hashes'].items():
        if path not in missing and digest(path) != expected:
            failures.append('Original asset hash mismatch: '+path)
    for row in rows:
        if not Path(row['audio_path']).is_file() or digest(row['audio_path']) != row['audio_sha256']:
            failures.append('Audio missing or changed for '+row['id'])
    free = shutil.disk_usage(out).free
    if free < 128*1024**2:
        failures.append('Less than128MiB workspace reserve; preserve existing outputs')
    record = dict(status='blocked' if failures else 'ready_for_execution', failures=failures,
                  checked_items=len(rows), assets=len(protocol['asset_hashes']), free_disk_bytes=free,
                  credential_present=credential_present, protocol_sha256=digest(out/'protocol.json'),
                  timestamp_ns=time.time_ns(), inference_executed=False)
    atomic_json(out/f'preflight_{record["timestamp_ns"]}.json', record)
    print(json.dumps(record, indent=2))
    if failures:
        raise RuntimeError('Preflight blocked; see preserved preflight record')
    return protocol, rows


def run(args):
    import numpy as np
    import soundfile as sf
    import torch
    out = Path(args.output)
    protocol, rows = preflight(out)
    module = importlib.import_module('baselines.raise.backends')
    sam_module = importlib.import_module('baselines.raise.sam_runtime')
    prompts = json.loads(Path('baselines/raise/prompts.json').read_text())
    torch.set_num_threads(4)
    llm = module.QwenAudio(protocol['qwen_path'], prompts, keep_loaded=False,
        gpu_memory=protocol['qwen_gpu_memory'], cpu_memory=protocol['qwen_cpu_memory'])
    router = None if protocol['component_route'] else module.SemanticRouter(prompts['router'])
    generator = module.AuditoryImagination(protocol['stable_config'], protocol['stable_path'],seed=protocol['seed'])
    extractor = sam_module.OffloadedSAMExtractor(protocol['sam_path'])
    ph = digest(out/'protocol.json')
    predictions = []
    for index, row in enumerate(rows):
        if shutil.disk_usage(out).free < 128*1024**2:
            raise RuntimeError('Storage reserve reached before next question/API call')
        torch.manual_seed(protocol['seed']); np.random.seed(protocol['seed']); random.seed(protocol['seed'])
        directory = out/'questions'/f'{index:04d}'
        directory.mkdir(parents=True, exist_ok=True)
        store = StageStore(directory, ph, torch.cuda.synchronize,
                           torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated)
        audio, rate = sf.read(row['audio_path'], dtype='float32', always_2d=True)
        mono = module.AudioClip(audio, rate).mono(16000)
        clip = module.AudioClip(mono[:480000], 16000)
        signature = dict(input=row, retained_samples=len(clip.samples), retained_sample_rate=16000)

        def route():
            if protocol['component_route']:
                return dict(route=protocol['component_route'], source='explicit_component_request',
                            actual_GPT_router=False), []
            value = router(row['question'], row['choices'])
            return dict(route=value, returned_model=router.returned_model,
                        usage=router.last_usage, actual_GPT_router=True), []

        def raw_llm(kind):
            raw = llm._call([clip], prompts[kind]+'\n'+llm.options(row['question'], row['choices']))
            return dict(raw=raw, calls=llm.calls[:]), []

        def save_clip(name, value):
            samples = np.asarray(value.samples, dtype=np.float32)
            if not samples.size or not np.isfinite(samples).all():
                raise ValueError('Invalid real backend waveform')
            path = directory/(name+'.wav')
            if path.exists():
                # A prior interrupted stage may have left a waveform; preserve it.
                path = directory/f'{name}_attempt_{time.time_ns()}.wav'
            sf.write(path, samples, value.sample_rate, subtype='FLOAT')
            return dict(path=str(path), sha256=digest(path), sample_rate=value.sample_rate,
                        samples=len(samples), channels=1 if samples.ndim==1 else samples.shape[1])

        def generate(i, prompt):
            value = generator(prompt, steps=50, guidance=7., duration=5.)
            record = save_clip(f'reference_{i}', value)
            return dict(**record, prompt=prompt), [record['path']]

        def extract(description):
            value = extractor(clip, description)
            record = save_clip('extracted', value)
            residual = save_clip('residual', extractor.last_residual)
            return dict(**record, rms=module.rms_energy(value), residual=residual,
                        model_evidence=extractor.last_evidence), [record['path'], residual['path']]

        def answer(effective, generated):
            evidence = [clip] if effective in ('DIRECT','IMAGINE') else []
            for record in generated:
                if digest(record['path']) != record['sha256']:
                    raise ValueError('Saved evidence changed')
                samples, sr = sf.read(record['path'], dtype='float32', always_2d=True)
                if effective == 'EXTRACT':
                    expected = record['model_evidence']['input_samples']
                    padding = record['model_evidence']['output_padding_samples']
                    if len(samples) != expected + padding or padding < 0:
                        raise ValueError('Inconsistent original SAM output support')
                    samples = samples[:expected]
                evidence.append(module.AudioClip(samples, sr))
            value = llm.answer(evidence, row['question'], row['choices'])
            return dict(answer=value, calls=llm.calls[:]), []

        from .structured_candidates import parse
        result = route_workflow(store, dict(router=route, validate=lambda:raw_llm('validate'),
            describe=lambda:raw_llm('describe'), generate=generate, extract=extract, answer=answer),
            signature, row['choices'], protocol['energy_threshold'],
            candidate_parser=parse if protocol['candidate_format_profile']=='structured_literals' else None)
        attempts = [json.loads(p.read_text()) for p in directory.glob('*_attempt_*.json')]
        result.update(id=row['id'], index=index, protocol_sha256=ph,
            audio_sha256=row['audio_sha256'], duration_seconds=len(audio)/rate,
            retained_samples=len(clip.samples), truncated_samples=max(0,len(mono)-480000),
            actual_stage_attempts=len(attempts), failed_stage_attempts=sum(r['status']=='failed' for r in attempts),
            unfinished_stage_attempts=sum(r['status']=='running' for r in attempts),
            measured_seconds_including_retries=sum(r.get('seconds',0.) for r in attempts),
            peak_gpu_allocated_bytes=max((r.get('peak_gpu_allocated_bytes') or 0 for r in attempts),default=0),
            stage_receipt_hashes={p.name:digest(p) for p in directory.glob('*.json') if p.name!='prediction.json'})
        atomic_json(directory/'prediction.json', result)
        predictions.append(result); llm.calls.clear()
        print(json.dumps(dict(completed=index+1,total=len(rows),id=row['id'],route=result['requested_route'],
                              effective=result['effective_route'])),flush=True)
    write_jsonl(out/'predictions.jsonl', predictions)
    atomic_json(out/'completion.json', dict(status='completed_actual_inference', items=len(predictions),
        protocol_sha256=ph, predictions_sha256=digest(out/'predictions.jsonl'),
        actual_semantic_router=protocol['component_route'] is None,
        full_public_cohort=protocol['component_route'] is None and len(predictions)==1000,
        original_paper_reproduction=False))


def score(args):
    import importlib.util
    out = Path(args.output)
    protocol, plan = verify_inputs(out)
    done = json.loads((out/'completion.json').read_text())
    if done['protocol_sha256'] != digest(out/'protocol.json') or done['predictions_sha256'] != digest(out/'predictions.jsonl'):
        raise ValueError('Incomplete or changed predictions')
    rows = read_jsonl(out/'predictions.jsonl')
    if len(rows)!=len(plan) or [r['id'] for r in rows]!=[r['id'] for r in plan] or done['items']!=len(plan):
        raise ValueError('Complete frozen cohort required')
    if digest(protocol['metadata_path'])!=protocol['metadata_sha256'] or digest(protocol['scorer_path'])!=protocol['scorer_sha256']:
        raise ValueError('Grading sources changed')
    gt={r['id']:r for r in read_jsonl(protocol['metadata_path'])}
    spec=importlib.util.spec_from_file_location('raise_original_grader', protocol['scorer_path'])
    grader=importlib.util.module_from_spec(spec);spec.loader.exec_module(grader)
    evaluated=[]
    for prediction, planned in zip(rows,plan):
        directory=out/'questions'/f'{prediction["index"]:04d}'
        for name, expected in prediction['stage_receipt_hashes'].items():
            if digest(directory/name)!=expected:raise ValueError('Stage receipt changed')
        if prediction['unfinished_stage_attempts']:
            raise ValueError('An interrupted attempt has unmeasured duration; resolve cost audit before scoring')
        label=gt[prediction['id']]
        if label['question']!=planned['question'] or label['choices']!=planned['choices']:
            raise ValueError('Question/choice annotation mismatch')
        answer=prediction['answer']
        if answer['valid'] and (type(answer['choice']) is not int or not 0<=answer['choice']<len(label['choices'])):
            raise ValueError('Invalid declared choice')
        text=label['choices'][answer['choice']] if answer['valid'] else answer['raw']
        evaluated.append(dict(prediction, reference_answer=label['answer'],
            strict_correct=bool(answer['valid'] and text==label['answer']),
            author_correct=bool(grader.string_match(label['answer'],text,label['choices']))))
    write_jsonl(out/'scored_questions.jsonl',evaluated)
    summary=dict(status='scored_completed_cohort',items=len(rows),profile=protocol['profile'],
        strict_correct=sum(r['strict_correct'] for r in evaluated),
        author_correct=sum(r['author_correct'] for r in evaluated),
        actual_GPT_router=done['actual_semantic_router'],full_public_cohort=done['full_public_cohort'],
        original_paper_reproduction=False,summary_scope='Component cohort is not full RAISE or a dataset accuracy estimate',
        measured_stage_seconds_including_retries=sum(r['measured_seconds_including_retries'] for r in evaluated),
        peak_gpu_allocated_bytes=max(r['peak_gpu_allocated_bytes'] for r in evaluated),
        route_counts={route:sum(r['requested_route']==route for r in evaluated) for route in ('DIRECT','IMAGINE','EXTRACT')},
        effective_route_counts={route:sum(r['effective_route']==route for r in evaluated) for route in ('DIRECT','IMAGINE','EXTRACT')},
        fallback_items=sum(r['fallback_reason'] is not None for r in evaluated),
        protocol_sha256=digest(out/'protocol.json'),scored_questions_sha256=digest(out/'scored_questions.jsonl'),
        FLOPs=None,acoustic_hallucination_rate=None)
    if done['full_public_cohort']:
        summary.update(strict_accuracy=summary['strict_correct']/len(rows), author_accuracy=summary['author_correct']/len(rows),
                       summary_scope='Full public cohort with disclosed reconstruction settings; not confirmed original paper protocol')
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','preflight','run','score'])
    parser.add_argument('--output',required=True)
    parser.add_argument('--dataset',choices=list(DATASETS),default='mmar')
    parser.add_argument('--component-route',choices=['DIRECT','IMAGINE','EXTRACT'])
    parser.add_argument('--component-count',type=int,default=3)
    parser.add_argument('--component-selection',choices=['sound_prefix','prior_producing_fixture'],default='sound_prefix')
    parser.add_argument('--candidate-format',choices=['strict_json','structured_literals'],default='structured_literals')
    parser.add_argument('--qwen-gpu-memory',default='10GiB')
    args=parser.parse_args()
    if args.stage=='prepare':prepare(args)
    elif args.stage=='preflight':preflight(Path(args.output))
    elif args.stage=='run':run(args)
    else:score(args)


if __name__=='__main__':main()
