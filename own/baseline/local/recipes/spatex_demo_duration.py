"""Trace the source cuts and array of each published demo ID at the two official builder durations."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import torchaudio

from spatex_scene_seed import base, builder, dataset, read, root, sha, src, validation_seed


class ReachedRoom(Exception):
    pass


def fingerprint(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def trace_sources(scene, seconds, render):
    ds, _ = builder._make_dataset(float(seconds), 500, builder._subset_configs()[scene['subset']])
    loads, geometry = [], {}
    native_load, native_room = dataset._load_wav, ds._spatialize_reverb

    def load(path, rate, length, rng):
        calls = []
        native_draw = rng.randint
        def draw(low, high):
            start = native_draw(low, high)
            calls.append((low, high, start))
            return start
        state = sha_state(rng)
        with patch.object(rng, 'randint', draw):
            dry = native_load(path, rate, length, rng)
        wave, hz = torchaudio.load(path)
        full = torchaudio.transforms.Resample(hz, rate)(wave.mean(0))
        start = calls[0][2] if calls else 0
        assert calls == ([(0, len(full)-length, start)] if len(full)>length else [])
        used = min(length, len(full)-start)
        assert torch.equal(dry[:used], full[start:start+used]) and not torch.count_nonzero(dry[used:])
        loads.append(dict(file=Path(path).name, source_sha256=sha(Path(path)), rate=rate,
                          before_rng=state, after_rng=sha_state(rng), source_frames=len(full),
                          cut_start=start, cut_stop=start+used, right_zero_padding=length-used,
                          selected_frames=length, dry_sha256=fingerprint(dry.numpy())))
        return dry

    def room(target, others, azimuths, rng, xyz):
        geometry.update(azimuths=azimuths, microphones=len(xyz), mic_xyz_sha256=fingerprint(xyz.numpy()),
                        before_room_rng=sha_state(rng))
        if render:
            return native_room(target, others, azimuths, rng, xyz)
        raise ReachedRoom

    sample = None
    with patch.object(dataset, '_compose_sample_seed', validation_seed), patch.object(dataset, '_load_wav', load), patch.object(ds, '_spatialize_reverb', room):
        try:
            sample = ds[int(scene['source_scene'])]
        except ReachedRoom:
            assert not render
    assert len(loads) == 4 and geometry and (sample is not None) == render
    return dict(sources=loads, **geometry), sample


def sha_state(rng):
    return hashlib.sha256(json.dumps(rng.getstate(), separators=(',', ':')).encode()).hexdigest()


def offsets(long, short):
    """Find every frame-aligned exact PCM subsequence in one channel."""
    haystack = np.ascontiguousarray(long, dtype='<i2').tobytes()
    needle = np.ascontiguousarray(short, dtype='<i2').tobytes()
    result = []
    pos = haystack.find(needle)
    while pos >= 0:
        if pos % 2 == 0:
            result.append(pos//2)
        pos = haystack.find(needle, pos+1)
    return result


def run(name):
    evidence = base/'evidence/inputs'
    author_manifest = src/'docs/demo/manifest.json'
    demo = next(row for row in read(author_manifest)['scenes'] if row['id']==name)
    past = read(evidence/'spatex-published-scene-seeds.json')
    known = next(row for row in past['results'] if row['scene']==name)
    code = read(evidence/'spatex-generator-history.json')['code_sha256']
    assert all(sha(src/p)==v for p,v in code.items())
    table = read(evidence/'spatex-scene-channels.json')
    subset = demo['subset']
    table_source = table['subsets'][subset]
    author_csv = subprocess.check_output(['git','-C',src,'show',table['author_commit']+':'+table_source['author_file']])
    assert hashlib.sha256(author_csv).hexdigest() == table_source['author_csv_sha256']
    uid = demo['source_scene']
    author_count = int(next(row for row in csv.DictReader(io.StringIO(author_csv.decode())) if row['sample_id']==uid)['n_valid_mics'])
    builder.COMMON['input_dir'] = str(root/'data/libri-verified/LibriSpeech')
    source_dir = root/'outputs/spatex-recovered-seed'
    saved = source_dir/'data/seg_2s'/subset
    # Check signed outputs before deciding whether a room simulation is needed.
    cached = (saved/'meta'/f'{uid}.json').is_file()
    receipt = evidence/f'spatex-demo-duration-{name}.json'
    prior = read(receipt) if receipt.is_file() else None
    two, sample = trace_sources(demo, 2, not cached and not prior)
    six, _ = trace_sources(demo, 6, False)
    assert [s['file'] for s in two['sources']] == [s['file'] for s in six['sources']] == known['waveform_inputs']
    assert two['sources'][0]['before_rng'] == six['sources'][0]['before_rng']
    assert six['azimuths'][0] == demo['azimuth'] and six['microphones']==demo['microphones']
    assert two['microphones'] == author_count
    paths = {}
    if cached:
        index = read(source_dir/(subset+'-500-inputs.json'))
        files = [saved/'meta'/f'{uid}.json'] + [saved/role/f'{uid}.wav' for role in ('target','enrollment','mixture')]
        assert [sha(p) for p in files] == index['sha256'][uid]
        meta = read(files[0])
        paths = {role:saved/role/f'{uid}.wav' for role in ('target','mixture')}
    elif prior:
        assert prior['source_scene']==uid and prior['two_seconds']==two
        assert set(prior['pcm'])=={'target','mixture'}
        paths = {role:root/value['two_second_wav'] for role,value in prior['pcm'].items()}
        assert all(sha(path)==prior['pcm'][role]['two_second_wav_sha256'] for role,path in paths.items())
    else:
        meta = sample['metadata']
        out = root/'outputs/spatex-scene-duration-control'/name
        out.mkdir(parents=True, exist_ok=True)
        for role in ('mixture','target'):
            path = out/(role+'.wav')
            signal = sample[role][:two['microphones']]
            if path.exists():
                pcm, hz = sf.read(path, dtype='int16', always_2d=True)
                assert hz==8000 and np.array_equal(pcm, builder._to_int16(signal).T.numpy())
            else:
                builder._save_audio_int16(path, signal, 8000)
            paths[role] = path
    if cached or sample is not None:
        assert meta['source_azimuths_deg']==two['azimuths'] and meta['n_valid_mics']==two['microphones']
        assert fingerprint(np.array(meta['mic_xyz'][:two['microphones']],dtype='<f4'))==two['mic_xyz_sha256']
    pcm = {}
    for role,path in paths.items():
        original=root/'data/spatex-author-scenes'/f'{name}-{role}.wav'
        assert sha(original)==demo['source_hashes'][role]
        ref, hz = sf.read(original, dtype='int16', always_2d=True)
        short, rate = sf.read(path, dtype='int16', always_2d=True)
        assert hz==rate==8000 and len(ref)==48000 and short.shape==(16000,author_count)
        # Positive control detects an exact section even at a nonzero sample index.
        assert 8191 in offsets(ref[:,0], ref[8191:8191+len(short),0])
        anchors = offsets(ref[:,0], short[:,0])
        matches = [i for i in anchors if ref.shape[1]==short.shape[1] and np.array_equal(ref[i:i+len(short)],short)]
        pcm[role] = dict(original_wav_sha256=sha(original), two_second_wav=str(path.relative_to(root)),
                         two_second_wav_sha256=sha(path), channel_zero_exact_offsets=anchors,
                         all_channels_exact_offsets=matches)
    return dict(demo_manifest_sha256=sha(author_manifest), author_table_commit=table['author_commit'],
                author_table_sha256=table_source['author_csv_sha256'], generator_sha256=code,
                subset=subset, source_scene=uid, recovered_seed=42+int(uid),
                author_two_second_channels=author_count, author_demo_channels=demo['microphones'],
                two_seconds=two, six_seconds=six, pcm=pcm,
                scope='Compares released six-second demo PCM with two-second inputs produced using the recovered seed. Historical two-second reference WAVs are not present.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=('fixed','matched','unmatched'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    record=run(args.scene)
    dest=base/'evidence/inputs'/f'spatex-demo-duration-{args.scene}.json'
    pending=dest.with_suffix('.pending')
    pending.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    pending.replace(dest)
    print(args.scene, {s:[r['cut_start'] for r in record[s]['sources']] for s in ('two_seconds','six_seconds')},
          {s:r['channel_zero_exact_offsets'] for s,r in record['pcm'].items()})
