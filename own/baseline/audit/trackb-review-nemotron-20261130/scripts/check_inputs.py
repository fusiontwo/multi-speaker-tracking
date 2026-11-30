"""Inputs of the Nemotron Track B runs: audio identity, channel, references (read-only)."""
import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

R = Path('/home/yereum/speech-official-XyMSS1')
FORCED = R / 'src/forced'
FORCED_COMMIT = subprocess.run(['git', '-C', str(FORCED), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
tree = {}
for line in subprocess.run(['git', '-C', str(FORCED), 'ls-tree', '-r', 'HEAD'], capture_output=True, text=True).stdout.splitlines():
    meta, path = line.split('\t', 1)
    tree[path] = meta.split()[2]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def blob(p):
    d = Path(p).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()


ami = {r['session']: r for r in json.loads((R / 'data/ami/manifest.json').read_text()) if r['channel'] == 'sdm'}
ali = {r['session']: r for r in json.loads((R / 'data/nemotron-eval/manifest.json').read_text()) if r['condition'] == 'ali-far'}
ali_src = {Path(r['file']).stem: r for r in json.loads((R / 'data/alimeeting/manifest.json').read_text())['files']}
audio_hash_cache = {}
report = dict(forced_alignment_commit=FORCED_COMMIT, runs={}, problems=[])
canon = {}
for run in map(Path, sys.argv[1:]):
    kind = 'sdm' if '-sdm-' in run.name else 'ali-far'
    rows = [json.loads(l) for l in (run / 'audio.jsonl').read_text().splitlines()]
    sessions = []
    for row in rows:
        uid = Path(row['audio_filepath']).stem
        sessions.append(uid)
        target = Path(row['audio_filepath']).resolve()
        if target not in audio_hash_cache:
            audio_hash_cache[target] = sha(target)
        ref = Path(row['rttm_filepath'])
        rel = str(ref.relative_to(FORCED))
        ref_ok = tree.get(rel) == blob(ref)
        if kind == 'sdm':
            m = ami[uid]
            ok_audio = audio_hash_cache[target] == m['sha256'] and target == (R / 'data/ami' / m['file']).resolve()
            ok_chan = target.name == f'{uid}.Array1-01.wav'
            ok_dur = abs(row['duration'] - m['frames'] / 16000) < 1e-9
            ok_ref_dir = rel == f'AMI/test/{uid}.rttm'
        else:
            m = ali[uid]
            ok_audio = audio_hash_cache[target] == m['sha256'] and target == Path(m['file']).resolve()
            src = ali_src[target.stem]
            ok_chan = src['channels'] == 8 and src['member'].startswith('Test_Ali/Test_Ali_far/audio_dir/')
            ok_dur = abs(row['duration'] - m['frames'] / 16000) < 1e-9 and m['frames'] == src['frames']
            ok_ref_dir = rel == f'AliMeeting/Test_Ali_far/{uid}.rttm' and sha(ref) == m['reference_sha256']
        for name, ok in [('audio_hash', ok_audio), ('channel', ok_chan), ('duration', ok_dur), ('ref_path', ok_ref_dir),
                         ('ref_equals_forced_alignment_git_blob', ref_ok), ('offset0', row['offset'] == 0)]:
            if not ok:
                report['problems'].append([run.name, uid, name])
    key = json.dumps(sorted((Path(r['audio_filepath']).stem, str(Path(r['audio_filepath']).resolve()), r['duration'], r['rttm_filepath'])
                            for r in rows))
    canon.setdefault(kind, set()).add(hashlib.sha256(key.encode()).hexdigest())
    report['runs'][run.name] = dict(recordings=len(rows), sessions=sorted(sessions))
report['distinct_input_sets_per_dataset'] = {k: sorted(v) for k, v in canon.items()}
report['ami_test_sessions'] = sorted(ami)
report['ali_test_far_sessions'] = sorted(ali)
report['forced_alignment_test_files'] = dict(
    ami=sorted(p.split('/')[-1][:-5] for p in tree if p.startswith('AMI/test/')),
    ali_far=sorted(p.split('/')[-1][:-5] for p in tree if p.startswith('AliMeeting/Test_Ali_far/')))
report['audio_files_hashed'] = len(audio_hash_cache)
print(json.dumps(report, indent=1))
