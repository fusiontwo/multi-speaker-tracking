"""Recover the other two LibriSpeech sources in each author demo using the actual mixture."""
import argparse
import json

import numpy as np
from scipy import signal
import soundfile as sf

from verify_spatex_demo_source_band import band, validate_candidate
from verify_spatex_demo_utterances import base, read, root, search, sha, waveform


def identify(pilot):
    inputs = base/'evidence/inputs'
    libri = root/'data/libri-verified'
    catalog = inputs/'librispeech-test-clean.json'
    files = {libri/k:v for k,v in read(catalog)['files'].items() if k.endswith('.flac')}
    assert len(files) == 2620
    names = {p.name:p for p in files}
    assert len(names) == len(files)
    manifest = inputs/'spatex-published-scenes.json'
    authors = read(inputs/'spatex-author-wav.json')['recordings']
    selection = {r['subset']:r for r in read(inputs/'spatex-demo-source-roster.json')['results']}
    queries = []
    for scene in read(manifest)['scenes']:
        if pilot and scene['scene']!='fixed':
            continue
        source = selection[scene['subset']]
        if pilot:
            paths = {k:root/'outputs/spatex-author-scenes'/scene['scene']/f'generated-{k}.wav' for k in ('mixture','target')}
            for k,path in paths.items():
                assert sha(path)==scene['signals'][k]['generated_sha256']
            target = source['current_selection']['target']
        else:
            rows = {r['role']:r for r in authors if r['scene']==scene['scene']}
            paths = {k:root/'data/spatex-author-scenes'/r['file'] for k,r in rows.items()}
            for k,path in paths.items():
                assert sha(path)==rows[k]['wav_sha256']==scene['signals'][k]['original_source_sha256']
            target = source['released_target']
        mixture, target_channel = [waveform(paths[k]).astype(np.float64) for k in ('mixture','target')]
        gain = float(mixture@target_channel/(target_channel@target_channel))
        residual = (mixture-gain*target_channel).astype(np.float32)
        queries.append((scene, paths, source, target, gain, residual))
    if pilot:
        known = queries[0][2]['current_selection'].values()
        candidates = sorted(set(sorted(files)[:42]) | {names[n] for n in known})
    else:
        candidates = sorted(files)
    ranks = [[] for _ in queries]
    for path in candidates:
        assert sha(path)==files[path]
        clean = waveform(path)
        for ranking, (_,_,_,target,_,residual) in zip(ranks,queries):
            if path.name!=target:
                correlation, lag = search(clean,residual)
                ranking.append((abs(correlation),lag,path))
    groups = []
    for (scene,paths,source,target,gain,_),ranking in zip(queries,ranks):
        mixture, sr = sf.read(paths['mixture'],always_2d=True)
        assert sr==8000 and mixture.shape[0]==48000
        # Check the unmodified mixture in a disjoint frequency band and hold out its second half.
        high_band = signal.sosfilt(band,mixture,axis=0)
        best = []
        for score,lag,path in sorted(ranking,reverse=True)[:3]:
            candidate = dict(file=str(path.relative_to(libri)),sha256=files[path],lag_at_4khz=lag)
            validation = validate_candidate(high_band,candidate)
            best.append(dict(**candidate,absolute_discovery_correlation=score,microphones=validation['microphones']))
        expected = [source['current_selection'][f'interferer_{i}'] for i in (1,2)]
        if pilot:
            assert {v['file'].split('/')[-1] for v in best[:2]} == set(expected)
        groups.append(dict(scene=scene['scene'],subset=scene['subset'],index=source['declared_index'],
                           wav_sha256={k:sha(v) for k,v in paths.items()},target=target,
                           target_projection_gain=gain,released_generator_interferers=expected,ranked=best))
    result=dict(scope='Six-second generated positive control.' if pilot else 'Three six-second published mixtures.',
                candidates=len(candidates),libri_manifest_sha256=sha(catalog),scene_manifest_sha256=sha(manifest),scenes=groups)
    dest=inputs/('spatex-generated-interferer-control.json' if pilot else 'spatex-demo-interferers.json')
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temp.replace(dest)
    for scene in groups:
        print(scene['scene'],[(r['file'].split('/')[-1],round(r['absolute_discovery_correlation'],3),
              round(min(abs(m['held_out_second_half']) for m in r['microphones']),3)) for r in scene['ranked']])


def verify_source_extent():
    inputs = base/'evidence/inputs'
    original = inputs/'spatex-demo-interferers.json'
    rows = []
    for scene in read(original)['scenes']:
        path = root/'data/spatex-author-scenes'/(scene['scene']+'-mixture.wav')
        assert sha(path)==scene['wav_sha256']['mixture']
        mixture,sr = sf.read(path,always_2d=True)
        assert sr==8000 and len(mixture)==48000
        high_band=signal.sosfilt(band,mixture,axis=0)
        validated=[validate_candidate(high_band,rank,source_overlap=True) for rank in scene['ranked']]
        rows.append(dict(scene=scene['scene'],ranked=validated))
    report=dict(discovery_sha256=sha(original),band_hz=[2200,3600],
                method='Fit delay in the first half of the available dry utterance overlap, then test the remaining half.',
                results=rows)
    (inputs/'spatex-demo-interferers-source-support.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for row in rows:
        print(row['scene'],[[round(min(abs(r['held_out_second_half']) for r in v['microphones']),3),
                              round(max(abs(r['held_out_second_half']) for r in v['microphones']),3)] for v in row['ranked']])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--pilot',action='store_true')
    actions.add_argument('--verify-source-extent',action='store_true')
    args=parser.parse_args()
    if args.verify_source_extent:
        verify_source_extent()
    else:
        identify(args.pilot)
