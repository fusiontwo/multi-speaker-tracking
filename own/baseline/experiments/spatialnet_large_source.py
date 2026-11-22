"""Run the released Large architecture on the same full-pool mixer and score its eight-update control."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from evaluation.io import digest, read_jsonl, write_jsonl
from scripts.serial_experiments import save

M = Path('results/metrics')
TRAIN = M/'spatialnet_large_full_source'
EVAL = M/'spatialnet_large_eight_updates'
SMALL = M/'spatialnet_eight_updates_libricss'
ASSETS = Path('configs/spatialnet_recovered_original.json')


def train(first):
    command = [sys.executable, '-u', '-m', 'baselines.spatialnet.train_streaming',
               '--assets', str(ASSETS), '--size', 'large', '--epochs', '100', '--output', str(TRAIN)]
    if (TRAIN/'latest.pt').is_file():
        command.append('--resume')
    elif TRAIN.exists():
        # Retain the interrupted initialization before repeating it with the original seed.
        if any(TRAIN.glob('milestone*')) or any(TRAIN.glob('epoch_*.pt')):
            raise ValueError('Missing optimizer state for existing Large checkpoints')
        TRAIN.rename(TRAIN.with_name(TRAIN.name+f'.interrupted_initialization_{time.time_ns()}'))
    if first:
        command.extend(['--stop-after-update', '8'])
    os.execv(sys.executable, command)


def evaluate():
    import numpy as np
    import torch
    from baselines.spatialnet.system import SpatialSystem, paper_config
    from experiments import spatialnet_partial_cohort as cohort

    proof = json.loads((TRAIN/'milestone_8.json').read_text())
    checkpoint = Path(proof['checkpoint'])
    recipe = json.loads((TRAIN/'protocol.json').read_text())
    model_config = paper_config('large', True)
    if (proof['updates'] != 8 or proof['checkpoint_sha256'] != digest(checkpoint)
            or proof['protocol_sha256'] != digest(TRAIN/'protocol.json') or recipe['config'] != model_config):
        raise ValueError('Expected the registered full-source Large checkpoint')
    small = json.loads((SMALL/'protocol.json').read_text())
    small_score = json.loads((SMALL/'summary.json').read_text())
    if small_score['paired_sha256'] != digest(SMALL/'paired_utterances.jsonl') or small_score['protocol_sha256'] != digest(SMALL/'protocol.json'):
        raise ValueError('Small comparator provenance mismatch')
    records = read_jsonl(M/'libricss_original_asr_test/inputs.jsonl')
    inputs = [r for r in records if r['utterance_id'].endswith('_utterance_0')]
    if {r['utterance_id']: r['audio_sha256'] for r in inputs} != small['inputs'] or len(inputs) != 54:
        raise ValueError('Held-out waveform identity mismatch')
    EVAL.mkdir(exist_ok=True)
    protocol = dict(checkpoint=proof, small_protocol_sha256=digest(SMALL/'protocol.json'),
                    input_hashes=small['inputs'], grid=small['grid'], native_inference=digest(cohort.__file__),
                    runner=digest(__file__), registration=digest('configs/spatialnet_large_source.json'))
    lock = EVAL/'protocol.json'
    if lock.is_file() and json.loads(lock.read_text()) != protocol:
        raise ValueError('Different registered comparison')
    save(lock, protocol)
    group = EVAL/'first_utterances'
    group.mkdir(exist_ok=True)
    if not (group/'completion.json').exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['updates'] != 8 or saved['protocol_sha256'] != proof['protocol_sha256']:
            raise ValueError('Different optimizer state')
        model = SpatialSystem(model_config)
        model.load_state_dict(saved['state_dict'], strict=True)
        del saved
        torch.manual_seed(recipe['seed'])
        torch.set_num_threads(2)
        cohort.infer_group(model.cuda().eval(), inputs, group, small['grid'], digest(lock))
    native = json.loads((group/'completion.json').read_text())
    if (native['prefix'] != digest(lock) or native['utterances'] != 54 or
            any(native[key+'_sha256'] != digest(group/(key+'.jsonl')) for key in ['scored','separation'])):
        raise ValueError('Native decoding evidence mismatch')
    prior = {r['utterance_id']: r for r in read_jsonl(SMALL/'paired_utterances.jsonl')}
    rows = []
    for r in read_jsonl(group/'scored.jsonl'):
        s = prior[r['utterance_id']]
        if r['reference'] != s['reference'] or r['reference_words'] != s['reference_words']:
            raise ValueError('Different reference transcript')
        rows.append(dict(**r, small_errors=s['word_errors'], small_hypothesis=s['hypothesis'],
                         raw_errors=s['raw_errors'], parent=s['parent']))
    if len(rows)!=54 or len(set(r['utterance_id'] for r in rows))!=54:
        raise ValueError('Duplicate or missing comparison')
    pairs = EVAL/'paired_utterances.jsonl'
    write_jsonl(pairs, rows)
    strata = sorted(set(r['parent'] for r in rows))
    if len(strata) != 9:
        raise ValueError('Expected nine parent sessions')
    counts = np.array([[sum(r[k] for r in rows if r['parent']==p) for k in
                        ('reference_words','raw_errors','small_errors','word_errors')] for p in strata])
    words, raw, small_errors, large_errors = map(int, counts.sum(0))
    sample = counts[np.random.default_rng(2026).integers(0,9,(2000,9))].sum(1)
    diff = np.quantile((sample[:,3]-sample[:,2])/sample[:,0], [.025,.975]).tolist()
    save(EVAL/'summary.json', dict(recordings=54, parents=9, reference_words=words, raw_WER=raw/words,
         small_WER=small_errors/words, large_WER=large_errors/words, large_minus_small_ci95=diff,
         optimizer_updates=8, small_only_exact=sum(r['small_errors']==0 and r['word_errors']>0 for r in rows),
         large_only_exact=sum(r['small_errors']>0 and r['word_errors']==0 for r in rows),
         RTF=native['seconds']/native['source_seconds'], peak_torch_bytes=native['peak_gpu_torch_bytes'],
         protocol_sha256=digest(lock), native_sha256=digest(group/'completion.json'), paired_sha256=digest(pairs),
         scope='Eight updates per architecture. Original utterance boundaries and reference-best output. The 54 utterances were previously evaluated. Bootstrap resamples nine common recording sessions.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['first-eight','evaluation','full'])
    stage = parser.parse_args().stage
    if stage == 'evaluation':
        evaluate()
    else:
        train(stage == 'first-eight')
