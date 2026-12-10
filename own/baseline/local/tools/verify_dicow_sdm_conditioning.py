"""Trace the raw DiariZen speaker labels into the official conditioning masks and scored ASR output."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from transformers import WhisperFeatureExtractor

from dicow_runs import aligned_path, base, cuts, reference_path, root, scored_recordings
from native_speaker_batches import cut_speakers, speaker_pairs

src = root / 'src/ts-asr'
sys.path[:0] = [str(src / 'src'), str(src)]
from data.local_datasets import LhotseLongFormDataset, load_cutsets


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def words_by_speaker(path):
    counts = Counter()
    for line in read(path):
        counts[line['speaker']] += len(line['words'].split())
    return counts


def mask_trace(dataset, cut, offset, speakers):
    window = cut.truncate(offset=offset, duration=30.0, preserve_id=True)
    masks = {s: np.ascontiguousarray(dataset.get_stno_mask(window, s)) for s in speakers}
    for mask in masks.values():
        assert mask.shape == (1500, 4) and np.allclose(mask.sum(axis=1), 1)
    return masks


def main():
    evidence = base / 'evidence/inputs'
    revision = read(base / 'locks/sources.json')['ts-asr']['commit']
    paths = ['utils/align_and_compute_der_between_cutsets.py', 'src/data/local_datasets.py']
    for path in paths:
        assert (src / path).read_bytes() == subprocess.check_output(['git', '-C', src, 'show', revision + ':' + path])
    reference = reference_path('ami/ami-sdm_cutset_test')
    aligned = aligned_path('ami-sdm')
    manifests = [reference, aligned]
    cuts_by_mode = [cuts(p) for p in manifests]
    pairs = [speaker_pairs(c) for c in cuts_by_mode]
    partners = [{s: p for p in mode for s in p} for mode in pairs]
    cutsets = [load_cutsets([str(p)], False)[0] for p in manifests]
    feature = WhisperFeatureExtractor.from_pretrained(root / 'models/dicow', local_files_only=True)
    datasets = [LhotseLongFormDataset(cset, feature_extractor=feature) for cset in cutsets]
    frontend = root / 'outputs/diarizen-gpu-batch4-sdm'
    recordings = {r['uri']: r for r in read(frontend / 'recordings.json')}
    scores, emma, decoded = [], [], []
    for mode in ('oracle', 'diar'):
        name = 'dicow-ami-sdm-' + mode + '-ctc-native'
        scores.append(read(evidence / (name + '-all-word-errors.json')))
        emma.append(read(evidence / (name + '-all-emma-score.json')))
        assert emma[-1]['native'] == emma[-1]['emma']
        decoded.append({cut['recording']['id'][4:]: (Path(row['tcp_wer_hyp_json']), report, attempt)
                        for attempt, report, cut, row in scored_recordings(root / 'outputs' / name)})
    assert scores[0]['rows'].keys() == scores[1]['rows'].keys() == recordings.keys()
    assert emma[0]['official_reference_sha256'] == emma[1]['official_reference_sha256']
    assert all(scores[0][k] == scores[1][k] for k in ('manifest_sha256', 'source_commit', 'weights_sha256', 'checkpoint_revision'))
    assert scores[0]['manifest_sha256'] == sha(reference)
    rows = {}
    for ref, hyp in zip(*cuts_by_mode, strict=True):
        assert ref['id'] == hyp['id'] and ref['recording'] == hyp['recording']
        uid = ref['recording']['id'][4:]
        a, b = [s['rows'][uid] for s in scores]
        assert a['wav_sha256'] == b['wav_sha256'] == recordings[uid]['input_sha256']
        assert a['reference_sha256'] == b['reference_sha256'] and a['tcp']['length'] == b['tcp']['length']
        ref_spk, aligned_spk = [set(cut_speakers(c)) for c in (ref, hyp)]
        raw_rttm = frontend / (uid + '.rttm')
        assert sha(raw_rttm) == recordings[uid]['output_sha256']
        raw_spk = {line.split()[7] for line in raw_rttm.read_text().splitlines() if line.startswith('SPEAKER ')}
        sentinel = [s for s in hyp['supervisions'] if s['speaker'] == '-1']
        out_words = []
        runtimes = []
        for mode, scored in enumerate((a, b)):
            pred, report, attempt = decoded[mode][uid]
            assert sha(pred) == scored['hypothesis_sha256'] and sha(report) == scored['native_csv_sha256']
            out_words.append(words_by_speaker(pred))
            runtimes.append(sha(attempt / 'decode/runtime.json'))
        cmp_fields = ('errors', 'length', 'insertions', 'deletions', 'substitutions')
        r = dict(raw_audio_sha256=a['wav_sha256'], reference_sha256=a['reference_sha256'],
                 hypothesis_sha256=[a['hypothesis_sha256'], b['hypothesis_sha256']], runtime_sha256=runtimes,
                 reference_speakers=sorted(ref_spk), raw_speakers=sorted(raw_spk), aligned_speakers=sorted(aligned_spk),
                 matched_targets_with_changed_batch=sum(partners[0][ref['id'], s] != partners[1][ref['id'], s] for s in ref_spk & aligned_spk),
                 reference_words=a['tcp']['length'], tcp_errors=[a['tcp']['errors'], b['tcp']['errors']],
                 tcp_difference={k: b['tcp'][k] - a['tcp'][k] for k in cmp_fields},
                 sentinel_turns=len(sentinel), sentinel_sum_of_durations_s=sum(s['duration'] for s in sentinel),
                 emitted_words=out_words)
        if sentinel:
            # Pick a window by its first unmapped interval in time, before inspecting any ASR errors.
            offset = max(0, min(min(s['start'] for s in sentinel) - 1, hyp['duration'] - 30.0))
            example = cutsets[1][hyp['id']]
            window = example.truncate(offset=offset, duration=30.0, preserve_id=True)
            mask = mask_trace(datasets[1], example, offset, ['-1'])['-1']
            assert any(s.speaker == '-1' for s in window.supervisions)
            assert not np.any(mask[:, 1]) and not np.any(mask[:, 3]) and np.any(mask[:, 2])
            r['sentinel_control'] = dict(start_s=offset, frames=len(mask), native_mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                                         channel_sums=mask.sum(axis=0, dtype=np.float64).tolist())
        rows[uid] = r
    uid = cuts_by_mode[0][0]['id']
    examples = [c[uid] for c in cutsets]
    speakers = sorted({s.speaker for s in examples[0].truncate(duration=30.0).supervisions}
                      & {s.speaker for s in examples[1].truncate(duration=30.0).supervisions})
    masks = [mask_trace(d, c, 0, speakers) for d, c in zip(datasets, examples, strict=True)]
    pilot = {s: dict(different_frames=int(np.any(masks[0][s] != masks[1][s], axis=1).sum()),
                     hashes=[hashlib.sha256(m[s].tobytes()).hexdigest() for m in masks]) for s in speakers}
    assert len(rows) == 16 and any(v['different_frames'] for v in pilot.values())
    keys = ('errors', 'length', 'insertions', 'deletions', 'substitutions')
    totals = {k:sum(r['tcp_difference'][k] for r in rows.values()) for k in keys}
    assert all(totals[k] == emma[1]['emma'][k] - emma[0]['emma'][k] for k in keys)
    frontend_msce = sum(abs(len(r['reference_speakers']) - len(r['raw_speakers'])) for r in rows.values()) / len(rows)
    intermediate, = [r for r in read(evidence/'dicow-diarization-intermediates.json') if r['dataset'] == 'ami-sdm']
    assert intermediate['MSCE_observed'] == frontend_msce and intermediate['cutset_sha256'] == sha(aligned)
    result = dict(source_commit=revision, official_sources={p:sha(src/p) for p in paths}, weight_sha256=scores[0]['weights_sha256'],
                  cutset_sha256=[sha(p) for p in manifests], native_speaker_batches=[len(v) for v in pairs],
                  raw_frontend_mean_absolute_speaker_count_error=frontend_msce, recordings=rows,
                  first_window=dict(cut=uid, duration_s=30, speakers=pilot), tcp_errors_diar_minus_oracle=totals,
                  full_tcp_percent=[s['totals']['tcp']['wer_percent'] for s in scores],
                  scope='Within primary runs, oracle versus estimated masks on identical audio and scoring targets. Source-driven mask differences and batch partners are observable. No author per-recording decoder trace is available to attribute the residual paper gap.')
    output=evidence/'dicow-ami-sdm-conditioning-full.json'
    tmp=output.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(output)
    print(result['full_tcp_percent'], totals, [(u,r['emitted_words'][1].get('-1',0)) for u,r in rows.items() if r['sentinel_turns']])


if __name__ == '__main__':
    main()
