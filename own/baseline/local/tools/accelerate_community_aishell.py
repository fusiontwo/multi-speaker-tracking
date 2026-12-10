"""Serve verified microphone-one PCM for unopened AISHELL recordings in the native benchmark."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
run = root / 'outputs/community-benchmark-aishell4'
repeat = root / 'outputs/community-benchmark-independent-aishell4'
audio = run / 'protocol/audio'
stage = run / 'microphone1-pcm'
receipt = run / 'microphone1-transport.json'
proof = base / 'evidence/inputs/community-aishell-primary-transport.json'
order = (run / 'protocol/test.lst').read_text().splitlines()
assert len(order) == len(set(order)) == 20


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def open_inputs(pid):
    paths = set()
    try:
        for fd in (Path('/proc') / str(pid) / 'fd').iterdir():
            try:
                paths.add(fd.readlink())
            except FileNotFoundError:
                continue
    except FileNotFoundError:
        return paths
    return paths


def stage_next(pid):
    import torch
    from torchcodec.decoders import AudioDecoder
    sys.path.insert(0, str(base / 'recipes'))
    from community_benchmark import microphone1

    expected = [str(root/'env/community/bin/python'), str(base/'recipes/community_benchmark.py'),
                'aishell4', str(run)]
    cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    assert list(map(os.fsencode, expected)) == cmd[:4]
    if receipt.exists():
        document = read(receipt)
        assert document['pid'] == pid and document['initial_protocol_sha256'] == sha(run/'protocol.json')
        activate(pid, document)
        return
    assert not (run/'score.json').exists()
    assert read(run/'protocol.json')['audio_channel'] == 0
    matched = {}
    for independent in sorted((repeat/'native-details').glob('*.json')):
        primary = run/'native-details'/independent.name
        if primary.is_file():
            a, b = read(primary), read(independent)
            assert a == b
            matched[a['uri']] = dict(primary_native_detail_sha256=sha(primary),
                                     independent_native_detail_sha256=sha(independent))
    assert matched and all(read(base/'evidence/inputs/community-aishell-microphone1-encodings.json')['identical'].values())
    source = root / 'data/aishell4/test/wav'
    locked = {Path(r['rfilename']).stem:r['lfs']['sha256'] for r in read(base/'locks/aishell4.json')['files']
              if r['rfilename'].endswith('.flac')}
    completed = [uid for uid in order if (run/'native-details'/(uid+'.json')).exists()]
    assert completed == order[:len(completed)] and len(completed) < len(order)
    current = order[len(completed)]
    stage.mkdir(exist_ok=True)
    entries = {}
    for uid in order[len(completed)+1:]:
        raw = source / (uid+'.flac')
        link = audio / raw.name
        pcm = stage / (uid+'.wav')
        assert link.is_symlink() and link.resolve() == raw.resolve() and sha(raw) == locked[uid]
        # The release reader detects the container from its header. Exercise the unchanged registry name as well.
        alias = stage / raw.name
        info = microphone1(raw, pcm)
        if not alias.is_symlink():
            alias.symlink_to(pcm)
        assert alias.resolve() == pcm
        original, staged = AudioDecoder(str(raw)), AudioDecoder(str(alias))
        samples = []
        for offset in (0, info['frames']//2, info['frames']-16000):
            interval = (offset/16000, (offset+16000)/16000)
            a = original.get_samples_played_in_range(*interval).data
            b = staged.get_samples_played_in_range(*interval).data
            assert a.shape == (8,16000) and b.shape == (1,16000) and torch.equal(a[0],b[0])
            samples.append(dict(start_frame=offset, float32_sha256=hashlib.sha256(b.numpy().tobytes()).hexdigest()))
        entries[uid] = dict(source=str(raw), source_sha256=locked[uid], original_link=str(link.readlink()),
                            waveform=str(pcm), samples=samples, **info)
    # Every original still in flight retains its original path throughout inference.
    assert not (run/'native-details'/(current+'.json')).is_file()
    assert all(not (run/'native-details'/(uid+'.json')).exists() for uid in entries)
    assert not ({Path(r['source']).resolve() for r in entries.values()} & open_inputs(pid))
    document = dict(pid=pid, initial_protocol_sha256=sha(run/'protocol.json'), registry_sha256=sha(run/'protocol/database.yml'),
                    original_completed=completed, original_in_progress=current, original_encoding=order[:len(completed)+1],
                    matching_independent_pilot_recordings=matched, routed=[], verified_pcm=entries)
    save(receipt, document)
    activate(pid, document)


def activate(pid, document):
    originals = stage / 'original-links'
    originals.mkdir(exist_ok=True)
    for uid, row in document['verified_pcm'].items():
        link = audio / (uid+'.flac')
        retained = originals / link.name
        expected = Path(row['waveform'])
        if not retained.is_symlink():
            retained.symlink_to(row['original_link'])
        assert retained.resolve() == Path(row['source']).resolve()
        if link.resolve() != expected:
            assert link.resolve() == retained.resolve() and uid not in document['routed']
            assert not (run/'native-details'/(document['original_in_progress']+'.json')).exists()
            assert Path(row['source']).resolve() not in open_inputs(pid)
            assert sha(expected) == row['wav_sha256']
            temporary = stage / (uid+'.next')
            if not temporary.is_symlink():
                temporary.symlink_to(expected)
            assert temporary.resolve() == expected
            temporary.replace(link)
        if uid not in document['routed']:
            document['routed'].append(uid)
            save(receipt, document)
    print('Original encoding', len(document['original_encoding']), 'lossless PCM', len(document['routed']), flush=True)


def observe(pid):
    record = read(receipt)
    assert pid == record['pid'] and set(record['routed']) == set(record['verified_pcm'])
    observed_file = run/'microphone1-open-files.json'
    observations = read(observed_file) if observed_file.exists() else {}
    waves = {Path(v['waveform']).resolve():uid for uid,v in record['verified_pcm'].items()}
    while not (run/'score.json').exists() and Path('/proc', str(pid)).is_dir():
        for path in open_inputs(pid):
            uid = waves.get(path)
            if uid is not None and uid not in observations:
                observations[uid] = dict(open_file=str(path), time_ns=time.time_ns())
                save(observed_file, observations)
        time.sleep(.5)
    if not (run/'score.json').exists():
        raise RuntimeError('The primary benchmark exited without an aggregate score')


def verify():
    from diarization_score_files import community_score_file
    record = read(receipt)
    assert community_score_file(run) and record['registry_sha256'] == sha(run/'protocol/database.yml')
    assert record['initial_protocol_sha256'] == sha(run/'protocol.json')
    outputs = {r['uri']:r for r in read(run/'recordings.json')}
    assert set(outputs) == set(order)
    seen = read(run/'microphone1-open-files.json')
    assert set(record['routed']) == set(record['verified_pcm']) == set(seen)
    for uid, entry in record['verified_pcm'].items():
        assert sha(Path(entry['waveform'])) == entry['wav_sha256']
        assert sha(Path(entry['source'])) == entry['source_sha256'] == outputs[uid]['input_sha256']
        assert (audio/(uid+'.flac')).resolve() == Path(seen[uid]['open_file']) == Path(entry['waveform'])
    save(proof, dict(transport=record, observed_open_files=seen, verified_score_sha256=sha(run/'score.json')))
    print('Verified all', len(seen), 'routed recordings in the completed native benchmark', flush=True)


def compare_runs():
    import numpy as np
    import soundfile as sf
    from diarization_score_files import community_score_file
    assert proof.is_file()
    scores = []
    rosters = []
    for folder, environment in ((run,'community'),(repeat,'community-independent')):
        scores.append(read(community_score_file(folder)))
        protocol = read(folder/'protocol.json')
        assert Path(protocol['python']) == root/'env'/environment/'bin/python' and protocol['audio_channel'] == 0
        rosters.append({r['uri']:r for r in read(folder/'recordings.json')})
    assert set(order) == rosters[0].keys() == rosters[1].keys()
    transport = read(proof)['transport']
    comparison = {}
    for uid in order:
        a,b = (by_uri[uid] for by_uri in rosters)
        assert a['input_sha256'] == b['input_sha256'] and a['reference_sha256'] == b['reference_sha256']
        native = []
        for folder, row in ((run,a),(repeat,b)):
            detail = folder/'native-details'/(uid+'.json')
            assert sha(detail) == row['unrounded_annotation_and_score_sha256']
            assert sha(folder/row['observation_file']) == row['output_sha256']
            native.append(read(detail))
        assert not (run/a['observation_file']).samefile(repeat/b['observation_file'])
        selected = b['seekable_microphone1']
        if uid in transport['verified_pcm']:
            staged = transport['verified_pcm'][uid]
            assert all(staged[key] == selected[key] for key in ('frames','pcm_sha256','wav_sha256'))
        else:
            with sf.SoundFile(a['source']) as source:
                h = hashlib.sha256()
                assert source.channels == 8 and source.frames == selected['frames']
                for block in source.blocks(blocksize=65536,dtype='int16',always_2d=True):
                    h.update(np.ascontiguousarray(block[:,0],dtype='<i2').tobytes())
            assert h.hexdigest() == selected['pcm_sha256']
        comparison[uid] = dict(source_sha256=a['input_sha256'], microphone1_pcm_sha256=selected['pcm_sha256'],
            rttm_sha256=[a['output_sha256'],b['output_sha256']], same_rttm=a['output_sha256']==b['output_sha256'],
            same_segments=native[0]['segments']==native[1]['segments'], same_components=native[0]['components']==native[1]['components'],
            der_percent=[100*r['components']['diarization error rate'] for r in native])
    summary = dict(published_DER_percent=11.7,DER_percent=[s['DER_percent'] for s in scores],
                   native_csv_sha256=[s['csv_sha256'] for s in scores],
                   matched_counts={k:sum(row[k] for row in comparison.values()) for k in ('same_segments','same_components','same_rttm')},
                   inputs_and_outputs=comparison)
    save(proof.with_name('community-aishell4-pair.json'),summary)
    print(summary['DER_percent'],summary['matched_counts'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('stage','observe','verify','pair'))
    parser.add_argument('--pid',type=int)
    options=parser.parse_args()
    if options.action in ('stage','observe') and options.pid is None:
        parser.error('--pid must identify the original active raw benchmark')
    if options.action == 'stage':
        with (run/'.pcm-transport.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stage_next(options.pid)
    elif options.action == 'observe':
        observe(options.pid)
    elif options.action == 'verify':
        verify()
    else:
        compare_runs()
