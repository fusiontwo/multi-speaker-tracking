"""Compare every evaluated NOTSOFAR headset mix against the original integer PCM and forced labels."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf
import requests


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
data = root/'data'
close = data/'nsf-close'
metadata = data/'nsf-audio'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publisher_json(path):
    raw = (metadata/path).read_bytes()
    git_oid = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    assert git_oid == meta_files[str(path)]
    return json.loads(raw)


headsets = load(base/'locks/nsf-close.json')
metadata_lock = base/'locks/nsf-headset-metadata.json'
if not metadata_lock.is_file():
    mirror = load(base/'locks/nsf-audio.json')
    paths = sorted(v['rfilename'] for v in mirror['files']
                   if Path(v['rfilename']).name in ('gt_meeting_metadata.json','devices.json'))
    endpoint = f"https://huggingface.co/api/datasets/{headsets['id']}/paths-info/{headsets['sha']}"
    official = {}
    for i in range(0,len(paths),40):
        response = requests.post(endpoint, data={'paths':paths[i:i+40]},timeout=45)
        response.raise_for_status()
        official.update({v['path']:v['oid'] for v in response.json()})
    assert len(paths) == 160 and set(official) == set(paths)
    metadata_lock.write_text(json.dumps(dict(repo=headsets['id'],revision=headsets['sha'],files=official),indent=2)+'\n')
origin = load(metadata_lock)
assert origin['repo'] == headsets['id'] and origin['revision'] == headsets['sha']
meta_files = origin['files']
wave_files = {v['rfilename']: v['lfs']['sha256'] for v in headsets['files']}
manifest = load(data/'nemotron-eval/mhm.json')
by_meeting = defaultdict(list)
for row in manifest:
    by_meeting[Path(row['file']).stem].append(row)
archive = root/'docs/nsf-forced.tar.gz'
assert digest(archive) == load(base/'locks/nsf-forced.json')['sha256']
with tarfile.open(archive) as tar:
    references = {Path(m.name).stem: hashlib.file_digest(tar.extractfile(m), 'sha256').hexdigest()
                  for m in tar if m.isfile() and m.name.startswith('eval/') and m.name.endswith('.rttm')}
assert {v['session'] for v in manifest} == set(references) and len(manifest) == len(references) == 160
seen = set()
groups = Counter()
meetings = []
for meeting, rows in sorted(by_meeting.items()):
    assert len(rows) == 2 and len({(r['file'],r['sha256'],r['frames']) for r in rows}) == 1
    for r in rows:
        assert r['reference_sha256'] == references[r['session']] == digest(Path(r['ref']))
        assert r['session'][1:6] == meeting.removeprefix('MTG_')
    folder = Path('benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG')/meeting
    speakers = publisher_json(folder/'gt_meeting_metadata.json')
    devices = publisher_json(folder/'devices.json')
    names = {v['device_name']: folder/v['wav_file_names'] for v in devices if v['is_close_talk']}
    assert sorted(names) == sorted(speakers['ParticipantAliasToCtDevice'].values()) == sorted(rows[0]['headsets'])
    assert len(names) == speakers['NumParticipants']
    groups['3_4' if len(names) <= 4 else '5_7'] += len(rows)
    for path in names.values():
        assert digest(close/path) == wave_files[str(path)]
        seen.add(str(path))
    mix_path = Path(rows[0]['file'])
    assert digest(mix_path) == rows[0]['sha256']
    frames = 0
    max_error = 0
    with ExitStack() as stack:
        inputs = [stack.enter_context(sf.SoundFile(close/p)) for p in names.values()]
        mix = stack.enter_context(sf.SoundFile(mix_path))
        assert mix.subtype == 'PCM_24' and all(f.subtype == 'PCM_16' for f in inputs)
        assert all(f.samplerate == 16000 and f.channels == 1 and f.frames == rows[0]['frames'] for f in [mix, *inputs])
        for block in mix.blocks(blocksize=65536, dtype='int32'):
            # libsndfile left-justifies integer samples. Accumulate exactly in int64.
            summed = np.zeros(len(block),dtype='int64')
            for f in inputs:
                summed += f.read(len(block),dtype='int32')
            residual = np.abs(block.astype('int64') * len(names) - summed)
            max_error = max(max_error, int(residual.max()))
            frames += len(block)
    max_lsb = max_error / (256 * len(names))
    assert frames == rows[0]['frames'] and max_lsb <= 1
    meetings.append(dict(meeting=meeting, sessions=[r['session'] for r in rows], frames=frames,
                         inputs_sha256={n:wave_files[str(p)] for n,p in names.items()},
                         output_sha256=rows[0]['sha256'], max_error_pcm24_lsb=max_lsb))
assert len(meetings) == 80 and seen == set(wave_files) and groups == {'3_4':70, '5_7':90}
report = dict(revision=headsets['sha'], meetings=len(meetings), headsets=len(seen),sessions=len(manifest),
              frames=sum(m['frames'] for m in meetings), groups=groups,
              max_error_pcm24_lsb=max(m['max_error_pcm24_lsb'] for m in meetings),
              forced_reference_archive_sha256=digest(archive), rows=meetings)
(base/'evidence/inputs/nemo-nsf-headset-pcm.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k != 'rows'})
