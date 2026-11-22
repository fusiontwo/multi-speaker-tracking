"""Complete held-out original utterance ASR for a validated full-source checkpoint.

Uses bounded evaluation shards, original separation stitching and ASR. Oracle
stream assignment is the original evaluation convention, not a deployed policy.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import soundfile as sf
import torch
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.libricss_original_asr import original_inputs, decode, score_grid
from evaluation.validation_contract import require_session0_asr
from baselines.spatialnet.system import load_trained
from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.train_streaming import json_save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-run', required=True)
    parser.add_argument('--development', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epoch', type=int, help='Evaluate one completed supervised epoch with its own native development score')
    parser.add_argument('--assets', default='/dev/shm/multispeaker_libricss_asr/AM')
    args = parser.parse_args()
    train = Path(args.training_run)
    if args.epoch is None:
        checkpoint = train/'averaged.pt'
        done = json.loads((train/'completion.json').read_text())
        if done['status'] != 'completed_full_source_training_budget' or done['updates'] != done['epochs']*10000:
            raise ValueError('Completed full-source training budget required for the averaged result')
        expected_kind = 'spatialnet_averaged'
    else:
        if args.epoch < 1:
            raise ValueError('A completed epoch is required')
        checkpoint = train/f'epoch_{args.epoch:03d}.pt'
        done = json.loads(checkpoint.with_suffix('.json').read_text())
        if done['epoch'] != args.epoch or done['updates'] != 10000*args.epoch:
            raise ValueError('Expected a complete original-size epoch')
        expected_kind = 'spatialnet_supervised_epoch'
    if done['checkpoint_sha256'] != digest(checkpoint): raise ValueError('Training checkpoint hash changed')
    dev = json.loads(Path(args.development).read_text()); require_session0_asr(dev)
    if dev['checkpoint_sha256'] != digest(checkpoint) or dev['checkpoint_kind'] != expected_kind:
        raise ValueError('Native development ASR must match this training checkpoint')
    raw_dev_path = Path('results/metrics/libricss_original_asr_dev/summary.json')
    raw_dev = json.loads(raw_dev_path.read_text())
    choices = dict(model_development=dev['selection_parameters'],
        common_raw_development={k:raw_dev['corrected_dev_min'][k] for k in ['lmwt','word_insertion_penalty']})
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    protocol = dict(checkpoint_sha256=digest(checkpoint), development_sha256=digest(args.development),
        raw_development_sha256=digest(raw_dev_path), selections=choices,
        source_sha256=digest(__file__), split='test', shard_size=80,
        task='Original LibriCSS oracle-utterance separation+ASR; reference-based stream assignment',
        source_reuse_caveat='Official sessions are separated, but original LibriSpeech utterances/speakers overlap dev/test; see libricss_source_reuse.json',
        evaluation_history='Previously exposed local test set; not a new blind confirmatory dataset',
        original_paper_reproduction=False)
    if args.epoch is not None:
        protocol['supervised_epoch'] = args.epoch
        protocol['training_scope'] = 'Preselected intermediate epoch, before final checkpoint averaging'
    if (out/'protocol.json').exists():
        if json.loads((out/'protocol.json').read_text()) != protocol: raise ValueError('Evaluation resume protocol changed')
    else:
        json_save(out/'protocol.json', protocol)  # Freeze choices before loading test annotations.
    rows = original_inputs('test')
    if len(rows) != 4479: raise ValueError('Complete original held-out partition required')
    model, _ = load_trained(checkpoint, 'cuda'); model.eval(); torch.set_num_threads(4)
    records = {name:[] for name in choices}; costs = []
    for offset in range(0, len(rows), 80):
        current = rows[offset:offset+80]; work = out/f'shard_{offset//80:03d}'
        receipt = work/'completion.json'
        if receipt.exists():
            result = json.loads(receipt.read_text())
            for name in choices:
                p = work/f'{name}.jsonl'
                if digest(p) != result['prediction_hashes'][name]: raise ValueError('Stored prediction corruption')
                records[name].extend(read_jsonl(p))
            costs.append(result); continue
        if work.exists(): work.rename(work.with_name(work.name+f'.interrupted_{time.time_ns()}'))
        work.mkdir(); cache = OrderedDict(); separation = {}; started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        def provider(item):
            key = item['utterance_id']
            if key not in cache:
                wave, rate = sf.read(item['path'], dtype='float32', always_2d=True)
                if rate!=16000 or wave.shape[1]!=7 or digest(item['path'])!=item['audio_sha256']:
                    raise ValueError('Changed native seven-channel utterance')
                begin = time.perf_counter()
                with torch.inference_mode():
                    estimate, chunks = stitch(torch.from_numpy(wave.T).cuda(), model, sample_rate=rate)
                value = estimate.numpy()
                if value.shape != (2, len(wave)): raise ValueError('Complete two-stream output required')
                previous = separation.get(key, dict(seconds=0.,invocations=0))
                separation[key] = dict(seconds=previous['seconds']+time.perf_counter()-begin,
                    invocations=previous['invocations']+1,samples=len(wave),chunks=chunks,
                    float32_output_sha256=hashlib.sha256(value.astype('<f4',copy=False).tobytes()).hexdigest())
                cache[key] = value
                if len(cache)>8: cache.popitem(last=False)
            else: cache.move_to_end(key)
            return cache[key][item['output_stream']]
        inputs = [dict(row,decode_id=row['utterance_id']+f'_{i}',output_stream=i,channel=0)
            for row in current for i in range(2)]
        write_jsonl(work/'inputs.jsonl', inputs)
        # CPU AM matches the existing raw-channel comparator; only separation uses GPU.
        hypotheses, asr = decode(inputs, args.assets, work/'asr', device='cpu', provider=provider)
        scored = score_grid(current, hypotheses, streams=2)
        by_id = {r['utterance_id']:r for r in current}
        hashes = {}
        for name, selection in choices.items():
            chosen = next(r for r in scored if all(r[k]==v for k,v in selection.items()))
            selected = [dict(r, manifest_utterance_id=by_id[r['utterance_id']]['manifest_utterance_id'],
                session=by_id[r['utterance_id']]['session'], split='test',
                source_sha256=by_id[r['utterance_id']]['audio_sha256']) for r in chosen['utterances']]
            file = work/f'{name}.jsonl'; write_jsonl(file, selected)
            hashes[name] = digest(file); records[name].extend(selected)
        write_jsonl(work/'separation.jsonl', [dict(utterance_id=k,**v) for k,v in separation.items()])
        intermediates = [work/'asr'/n for n in ['lat.ark','rescored.ark','G.projected.fst']]
        removed = [dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)) for p in intermediates]
        result = dict(utterances=len(current), seconds=time.perf_counter()-started,
            peak_torch_bytes=torch.cuda.max_memory_allocated(), prediction_hashes=hashes,
            asr_provenance=asr, discarded_regenerable_intermediates=removed)
        json_save(receipt, result)
        for p in intermediates: p.unlink()
        costs.append(result); print(json.dumps(dict(evaluated=offset+len(current),total=len(rows))),flush=True)
    summary = {}
    for name, values in records.items():
        if len(values)!=4479 or len({r['utterance_id'] for r in values})!=4479: raise ValueError('Incomplete or duplicate evaluation')
        write_jsonl(out/f'{name}.jsonl',values)
        errors=sum(r['word_errors'] for r in values); words=sum(r['reference_words'] for r in values)
        summary[name]=dict(word_errors=errors,reference_words=words,WER=errors/words,
            predictions_sha256=digest(out/f'{name}.jsonl'))
    raw = {r['utterance_id']:r for r in read_jsonl('results/metrics/libricss_original_asr_test/predictions.jsonl')}
    recovery = []
    for row in records['common_raw_development']:
        before = raw[row['utterance_id']]
        if before['reference'] != row['reference']: raise ValueError('Paired reference mismatch')
        recovery.append(dict(utterance_id=row['utterance_id'],manifest_utterance_id=row['manifest_utterance_id'],
            session=row['session'],before_errors=before['word_errors'],after_errors=row['word_errors'],
            exact_utterance_recovered=before['word_errors']>0 and row['word_errors']==0,
            correct_utterance_damaged=before['word_errors']==0 and row['word_errors']>0,
            interpretation='Lexical ASR recovery/damage under evaluation-only oracle boundary and stream selection; not speaker-level discovery'))
    write_jsonl(out/'paired_word_recovery.jsonl',recovery)
    json_save(out/'completion.json',dict(status='completed_full_held_out_original_utterance_ASR',
        utterances=4479,recordings=54,results=summary,checkpoint_kind=expected_kind,
        supervised_epoch=args.epoch,checkpoint_sha256=digest(checkpoint),protocol_sha256=digest(out/'protocol.json'),
        measured_shard_runtime_seconds=sum(r['seconds'] for r in costs),
        peak_torch_allocated_bytes=max(r['peak_torch_bytes'] for r in costs),
        runtime_scope='Per-shard ASR loading, separation/features/ASR/grid scoring included; one-time SpatialNet loading excluded. Shared desktop GPU, FLOPs and total CPU/GPU resident peak unmeasured',
        paired_word_recovery_sha256=digest(out/'paired_word_recovery.jsonl'),
        original_paper_reproduction=False, full_A_to_E_complete=False))


if __name__ == '__main__': main()
