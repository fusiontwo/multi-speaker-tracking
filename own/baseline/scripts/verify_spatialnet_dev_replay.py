"""Replay two actual 2,100-update development inputs and verify the full WER table."""
import hashlib
import json
from pathlib import Path
import tempfile

import soundfile as sf
import torch
from torchaudio.functional import edit_distance

from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.system import SpatialSystem
from evaluation.io import digest, read_jsonl
from experiments.spatialnet_intermediate_dev import CASES, OUT, evaluate
from scripts.serial_experiments import save


def main():
    run = OUT / '2100'
    summary = json.loads((run / 'summary.json').read_text())
    signature = json.loads((run / 'protocol.json').read_text())
    checkpoint, recipe = CASES[2100]
    assert digest(checkpoint) == signature['weights_sha256']
    assert digest(recipe) == signature['protocol_sha256']
    manifest = read_jsonl('results/manifests/sessions.jsonl')
    labels = {u['utterance_id']: u for s in manifest if s['dataset'] == 'libricss'
              for u in s['utterances']}
    matched = {}
    for split in ('dev', 'test'):
        path = Path('results/metrics') / f'libricss_original_asr_{split}' / 'inputs.jsonl'
        rows = read_jsonl(path)
        for row in rows:
            original = labels[row['manifest_utterance_id']]['text']
            assert original.replace('<SPOKEN_NOISE>', '').replace('<NOISE>', '').split() == row['reference']
        matched[split] = len(rows)
        if split == 'dev':
            dev = {row['utterance_id']: row for row in rows}
    assert matched == {'dev': 544, 'test': 4479} and len(dev) == 544

    edits = words = 0
    stored = {}
    transcripts = {}
    group_index = {}
    for name, expected in summary['groups'].items():
        path = run / name
        assert digest(path) == expected
        group = json.loads(path.read_text())
        for row, audio in zip(group['utterances'], group['audio'], strict=True):
            uid = row['utterance_id']
            assert uid == audio['utterance_id'] and uid not in stored
            assert row['reference'] == dev[uid]['reference']
            errors = edit_distance(row['reference'], row['hypothesis'])
            assert errors == row['word_errors'] == min(row['stream_errors'])
            assert audio['input_sha256'] == signature['inputs'][uid] == dev[uid]['audio_sha256']
            edits += errors
            words += len(row['reference'])
            stored[uid] = audio
            transcripts[uid] = row
            group_index[uid] = int(path.stem.split('_')[-1]) // 32
    assert set(stored) == set(dev)
    assert (edits, words, edits / words) == (summary['word_errors'], summary['reference_words'], summary['WER'])

    # Fixed examples cover both a padded single chunk and an overlapping seam.
    examples = [next(uid for uid in dev if uid.startswith('overlap_ratio_0.0_sil2.9')
                     and len(stored[uid]['chunks']) == 1),
                next(uid for uid in dev if uid.startswith('overlap_ratio_40.0_')
                     and len(stored[uid]['chunks']) > 1)]
    torch.set_num_threads(3)
    torch.manual_seed(signature['seed'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['updates'] == 2100 and state['protocol_sha256'] == digest(recipe)
    model = SpatialSystem(json.loads(recipe.read_text())['config']).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    del state
    replayed = []
    for uid in examples:
        original = dev[uid]
        assert digest(original['path']) == original['audio_sha256']
        wave, sr = sf.read(original['path'], dtype='float32', always_2d=True)
        assert wave.shape == (original['frames'], 7) and sr == 16000
        samples = torch.from_numpy(wave.T)
        outputs = {}
        for n_threads in (3, 4):
            torch.set_num_threads(n_threads)
            with torch.inference_mode():
                streams, chunks = stitch(samples, model, sample_rate=sr)
            hashes = [hashlib.sha256(stream.numpy().astype('<f4', copy=False).tobytes()).hexdigest()
                      for stream in streams]
            outputs[n_threads] = (streams, chunks, hashes)
        # In the original uninterrupted run the CPU decoder set four intra-op
        # threads after the first separation group. Match that numerical setting.
        original_threads = 3 if group_index[uid] == 0 else 4
        streams, chunks, hashes = outputs[original_threads]
        if hashes != stored[uid]['outputs'] or chunks != stored[uid]['chunks']:
            raise ValueError(f'Waveform replay differs for {uid} using {original_threads} threads')
        with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
            result_file = Path(temp) / 'group.json'
            torch.set_num_threads(3)  # Initial state on a freshly restarted worker
            evaluate(model, [original], signature['grid'], result_file, group_index[uid] * 32)
            resumed = json.loads(result_file.read_text())
        assert resumed['audio'][0]['outputs'] == hashes
        assert resumed['separator_cpu_threads'] == original_threads
        assert resumed['utterances'] == [transcripts[uid]]
        replayed.append(dict(utterance=uid, source_sha256=original['audio_sha256'],
                             samples=len(wave), chunks=len(chunks), output_sha256=hashes,
                             native_decoder_replay=resumed['utterances'][0],
                             matched_separator_threads=original_threads,
                             max_abs_thread_difference=(outputs[3][0]-outputs[4][0]).abs().max().item()))
    result = dict(annotation_rows=matched, rescored_utterances=len(dev), word_edits=edits,
                  reference_words=words, WER=edits / words, replayed=replayed,
                  checkpoint_sha256=digest(checkpoint), summary_sha256=digest(run / 'summary.json'),
                  resumed_runner_sha256=digest('experiments/spatialnet_intermediate_dev.py'),
                  verifier_sha256=digest(__file__),
                  scope='Two complete native input waveforms replayed through the trained separator and native ASR. '
                        'All stored selected-stream development transcripts rescored. '
                        'The decoder was not rerun on all 544 utterances in this check.')
    save(Path('results/logs/spatialnet_2100_independent_replay.json'), result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
