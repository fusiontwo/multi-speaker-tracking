"""Compare archived DiariZen RTTMs and run only the CPU scorer on the AISHELL meeting."""
import csv
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ART = BASE / '.artifacts'
SYSTEMS = ART / 'outputs'
CHECK = ART / 'env/diarizen-official-torch211/check'
URI = 'L_R004S02C01'
SMOKE = 'EN2002a_30s'
EVIDENCE = BASE / 'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def describe(path, uid):
    rows = [r.split() for r in path.read_text().splitlines()]
    assert rows and all(r[0] == 'SPEAKER' and r[1] == uid for r in rows)
    return dict(path=str(path.relative_to(BASE)), sha256=sha(path), turns=len(rows),
                speakers=len({r[7] for r in rows}))


def recordings(folder):
    rows = read(folder / 'recordings.json')
    result = {r['uri']:r for r in rows}
    assert len(result) == len(rows)
    return result


def dscore(ref, hyp):
    env = dict(os.environ, TMPDIR=str(OUT), CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    command = [ART / 'env/diarizen-independent/bin/python', '-B', ART / 'src/diarizen/dscore/score.py',
               '-r', ref, '-s', hyp, '--collar', '0', '--n_digits', '15']
    run = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    return float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)', run.stdout, re.M)[1])


def official(folder, uid, batch):
    run = read(CHECK / folder / 'run.json')
    path = CHECK / folder / (uid + '.rttm')
    data = describe(path, uid)
    assert run['device'] == 'cpu' and run['torch'] == '2.1.1+cpu'
    assert run['repo'] == 'BUT-FIT/diarizen-wavlm-large-s80-md'
    assert run['segmentation_batch_size'] == run['embedding_batch_size'] == batch
    assert data['sha256'] == run['rttm_sha256'] and data['speakers'] == run['speakers']
    assert sha(Path(run['wav'])) == run['wav_sha256']
    return path, dict(**data, wav_sha256=run['wav_sha256'], call=run['call'], batch=batch)


def compare_smoke():
    _, baseline = official('smoke', SMOKE, 32)
    results = []
    for run, version, device, batch in [('diarizen-gpu-example', '2.8.0', 'GPU', 32),
                                       ('diarizen-gpu-batch4-smoke', '2.8.0', 'GPU', 4),
                                       ('diarizen-example-2', '2.1.1+cpu', 'CPU (earlier venv)', 32)]:
        folder = SYSTEMS / run
        receipt = recordings(folder)[SMOKE]
        desc = describe(folder / (SMOKE + '.rttm'), SMOKE)
        assert receipt['input_sha256'] == baseline['wav_sha256'] and receipt['output_sha256'] == desc['sha256']
        log = (ART / 'logs' / (run + '.log')).read_text()
        env_name = 'diarizen-gpu' if device == 'GPU' else 'diarizen'
        assert f'/env/{env_name}/lib/' in log and f"'batch_size': {batch}," in log
        assert f'torch=={version}' in (BASE / 'evidence/environments' / (env_name + '.txt')).read_text().splitlines()
        results.append(dict(**desc, version=version, device=device, batch=batch,
                            same_bytes=desc['sha256'] == baseline['sha256']))
    return dict(official=baseline, comparisons=results)


def compare_meeting():
    ref = CHECK / 'compare' / ('reference.' + URI + '.rttm')
    bundled = ART / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm'
    assert ref.read_bytes().splitlines() == [l for l in bundled.read_bytes().splitlines() if l.split()[1] == URI.encode()]
    saved = read(EVIDENCE / 'diarizen-official-environment-check.json')
    cross = SYSTEMS / 'diarizen-sox-crossover-cpu'
    receipts = {r['input']:r for r in read(cross / 'recordings.json')['reports']}
    results = {}
    for key, variant, name in [('A', 'primary', 'diarizen-aishell4-sox'), ('B', 'repeat', 'diarizen-independent-aishell4')]:
        path, base = official(key + '-b4', URI, 4)
        folder = SYSTEMS / name
        prep, = [r for r in map(json.loads, (folder/'preprocessing.jsonl').read_text().splitlines()) if r['uri'] == URI]
        rec = recordings(folder)[URI]
        assert prep['mono_wav_sha256'] == base['wav_sha256'] and prep['lossless_sha256'] == rec['input_sha256']
        assert receipts[variant]['waveform_sha256'] == rec['input_sha256']
        wav = CHECK / 'inputs' / f'{URI}.{key}.wav'
        pcm, rate = sf.read(wav, dtype='int16')
        assert rate == 16000 and pcm.ndim == 1
        pcm_hash = hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest()
        assert pcm_hash == saved['inputs']['files'][key]['pcm16_sha256']
        flac = folder / (URI + '.flac')
        if flac.is_file():
            assert sha(flac) == prep['lossless_sha256']
            decoded, rate = sf.read(flac, dtype='int16')
            assert rate == 16000 and np.array_equal(decoded, pcm)
        data = dict(official=base, pcm16_sha256=pcm_hash, original_source_sha256=prep['source_sha256'],
                    archived_wav=str(wav.relative_to(BASE)), original_flac_present=flac.is_file(),
                    official_DER_pct=dscore(ref, path), comparisons={})
        for device, hyp, expected in [('cpu', cross / variant / (URI + '.rttm'), receipts[variant]['crossover_hypothesis_sha256']),
                                      ('gpu', folder / (URI + '.rttm'), rec['output_sha256'])]:
            desc = describe(hyp, URI)
            assert desc['sha256'] == expected
            raw = hyp.read_bytes() == path.read_bytes()
            base_lines, hyp_lines = (Counter(p.read_text().splitlines()) for p in (path, hyp))
            der = dscore(ref, hyp)
            assert abs(der-saved['systems'][f'our_env_{device}_' + ('crossover_' if device=='cpu' else '') + 'batch4_' + key]['DER_percent_dscore_collar0']) < 1e-10
            data['comparisons'][device] = dict(**desc, batch=4, same_bytes=raw, DER_pct=der,
                        pairwise_DER_vs_official_pct=0.0 if raw else dscore(path, hyp),
                        only_official=list((base_lines-hyp_lines).elements()), only_comparator=list((hyp_lines-base_lines).elements()))
        results[key] = data
    with sf.SoundFile(CHECK/'inputs'/f'{URI}.A.wav') as a, sf.SoundFile(CHECK/'inputs'/f'{URI}.B.wav') as b:
        assert len(a) == len(b)
        changes, maximum = 0, 0
        for left, right in zip(a.blocks(blocksize=1000000, dtype='int32'), b.blocks(blocksize=1000000, dtype='int32'), strict=True):
            diff = (left >> 16) - (right >> 16)
            changes += int(np.count_nonzero(diff))
            maximum = max(maximum, int(np.abs(diff).max()))
    assert results['A']['original_source_sha256'] == results['B']['original_source_sha256']
    return dict(reference=describe(ref, URI), conversions=results, changed_pcm16_samples=changes, max_abs_pcm16_units=maximum,
                B_against_A_official_pairwise_DER_pct=dscore(CHECK/'A-b4'/f'{URI}.rttm', CHECK/'B-b4'/f'{URI}.rttm'))


def prior_readme_calls(meeting):
    rows = []
    for run in read(EVIDENCE/'diarizen-official-call-check.json')['runs']:
        for r in run['rows']:
            if r['uri'] != URI:
                continue
            key = {'diarizen-aishell4-sox':'A', 'diarizen-independent-aishell4':'B'}[r['run']]
            base = meeting['conversions'][key]
            assert r['pcm_sha256'] == base['pcm16_sha256'] and run['torch'] == '2.8.0+cu128'
            kept = r.get('kept_rttm')
            if kept:
                assert sha(Path(kept)) == r['official_call_rttm_sha256']
            rows.append(dict(input=key, device=run['device'], segmentation_batch=r['official_call_batch_size'],
                             recorded_embedding_batch=r.get('official_call_embedding_batch_size'),
                             sha256=r['official_call_rttm_sha256'], same_hash_as_official_211=r['official_call_rttm_sha256']==base['official']['sha256'],
                             evidence='RTTM rehashed' if kept else 'prior receipt only'))
    return rows


def ready_pairs():
    rows = []
    summary = {}
    for model in ('diarizen','diarizen-v2'):
        for corpus in ('sdm', 'alimeeting', 'nsf', 'msdwild', 'voxconverse'):
            a, b = [SYSTEMS/f'{model}{suffix}-b32-{corpus}' for suffix in ('', '-independent')]
            left, right = recordings(a), recordings(b)
            assert left.keys() == right.keys()
            tables = [(d/'dscore.txt').read_text().strip().splitlines() for d in (a, b)]
            ders = [{r.split()[0]:r.split()[1] for r in t[2:-1]} for t in tables]
            assert ders[0] == ders[1] and ders[0].keys() == left.keys()
            assert tables[0][-1].split()[3] == tables[1][-1].split()[3]
            for uid, rec in left.items():
                other = right[uid]
                assert rec['torch'] == other['torch'] == '2.8.0+cu128' and rec['device'] == other['device'] == 'cuda'
                assert rec['input_sha256'] == other['input_sha256']
                assert sha(a/(uid+'.rttm')) == sha(b/(uid+'.rttm')) == rec['output_sha256'] == other['output_sha256']
                rows.append(dict(model=model, corpus=corpus, session=uid, stored_28_DER_pct=ders[0][uid],
                                 paired_28_rttm_sha256=rec['output_sha256']))
            summary[a.name] = dict(count=len(left), stored_DER_pct=float(tables[0][-1].split()[3]))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    (OUT/'diarizen-ready-28-recordings.tsv.gz').write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    return summary


if __name__ == '__main__':
    run_folders = sorted(p.parent.name for p in CHECK.glob('*/run.json'))
    assert run_folders == ['A-b4','B-b4','smoke']
    meeting = compare_meeting()
    older = SYSTEMS/'diarizen-ami-sdm'
    ready = SYSTEMS/'diarizen-b32-sdm'
    uid = 'EN2002b'
    old_rec, new_rec = [recordings(d)[uid] for d in [older, ready]]
    assert old_rec['input_sha256'] == new_rec['input_sha256'] == sha(ART/'data/ami/sdm/EN2002b.Array1-01.wav')
    assert old_rec['output_sha256'] == sha(older/(uid+'.rttm')) == sha(ready/(uid+'.rttm')) == new_rec['output_sha256']
    assert '/env/diarizen/lib/' in (ART/'logs/diarizen-ami-sdm.log').read_text()
    result = dict(official_completed=run_folders, README_example=compare_smoke(), AISHELL4=meeting,
                  supplementary_28_README_calls=prior_readme_calls(meeting), ready_28_AB=ready_pairs(),
                  earlier_local_211_EN2002b=dict(old=describe(older/(uid+'.rttm'), uid), ready=describe(ready/(uid+'.rttm'), uid),
                                                 matched_audio_sha256=old_rec['input_sha256']))
    (OUT/'diarizen-comparisons.json').write_text(json.dumps(result, indent=2)+'\n')
