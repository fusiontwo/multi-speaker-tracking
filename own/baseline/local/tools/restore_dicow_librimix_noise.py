"""Restore referenced extended WHAM! files and compare complete raw mixtures to the diarizer inputs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
upstream = root / 'src/lhotse-butf'
sys.path.insert(0, str(upstream))
from lhotse import CutSet, Recording
from lhotse.recipes.librimix import _extend_noise_recording, _read_metadata_csv


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('speakers', type=int, choices=(2, 3))
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--pilot', action='store_true', help='Check one mixture whose noise requires extension.')
mode.add_argument('--restore-only', action='store_true', help='Restore audio before the first inference, without diarizer receipts.')
args = parser.parse_args()
n = args.speakers
recipe_commit = json.loads((base/'locks/sources.json').read_text())['lhotse-butf']['commit']
subprocess.run(['git', '-C', upstream, 'diff', '--exit-code', recipe_commit, '--', 'lhotse/recipes/librimix.py'], check=True)
metadata_lock = json.loads((base/'locks/librimix-test.json').read_text())
meta = next(r for r in metadata_lock['files'] if r['path'].endswith(f'/libri{n}mix_test-clean.csv'))
csv_path = root/'data/dicow-mixture-metadata/librimix'/meta['path']
blob = csv_path.read_bytes()
assert len(blob) == meta['size'] and hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() == meta['sha']
rows = {r['mixture_ID']: r for r in _read_metadata_csv(csv_path)}
noise = root/'data/wham-test'
origin = noise/'manifest.json'
archived = next(r for r in json.loads((base/'evidence/execution-members.json').read_text())
                if r['member'] == 'data/wham-test/manifest.json')
assert sha(origin) == archived['raw_sha256']
sources = {Path(r['member']).stem: r for r in json.loads(origin.read_text())['files']}
extended = noise/f'extended-{n}'
extended.mkdir(exist_ok=True)
reference = root/f'data/manifests/librimix/librimix_cutset_libri{n}mix_test-clean_noisy.jsonl.gz'
folder = root/f'outputs/dicow-masks-libri{n}-both'
assert len(rows) == len(sources) == 3000
if not args.restore_only:
    expected = json.loads((folder/'recordings.json').read_text())
    observed = {r['cut_id']: r['input_sha256'] for r in expected}
    assert sha(reference) == json.loads((folder/'command.json').read_text())['input_cutset_sha256']
    assert len(expected) == len(observed) == 3000 and set(rows) == set(observed)
cuts = CutSet.from_file(reference)
assert len(cuts) == 3000
proof = {}
verified_sources = set()
with (extended/'.restore.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=extended) as temp:
    fcntl.flock(lock, fcntl.LOCK_EX)
    work = Path(temp)
    for cut in cuts:
        uid = cut.id
        row = rows[uid]
        noise_cut = cut.tracks[-1].cut
        assert len(cut.tracks) == n + 1 and noise_cut.id == 'noise'
        dest = Path(noise_cut.recording.sources[0].source)
        needs_extension = dest.parent == extended
        if args.pilot and not needs_extension:
            continue
        source_id = Path(row['noise_path']).stem
        raw = noise/sources[source_id]['file']
        if source_id not in verified_sources:
            assert sha(raw) == sources[source_id]['sha256']
            verified_sources.add(source_id)
        if needs_extension:
            original = Recording.from_file(raw, recording_id=source_id).perturb_volume(row['noise_gain'])
            assert original.duration < cut.duration and dest.name == f'{original.id}_{uid}.wav'
            if not dest.is_file():
                restored = _extend_noise_recording(original, cut, uid, work)
                assert restored.num_samples == noise_cut.recording.num_samples
                (work/dest.name).replace(dest)
        else:
            assert dest == raw
        if args.restore_only:
            continue
        mixed = work/'mixed.wav'
        cut.save_audio(mixed)
        wave_sha = sha(mixed)
        assert wave_sha == observed[uid], f'Raw model input differs for {uid}'
        assert uid not in proof
        proof[uid] = dict(noise_member=sources[source_id]['member'], extended=needs_extension, mixture_sha256=wave_sha)
        if needs_extension:
            proof[uid]['extended_noise_sha256'] = sha(dest)
        if args.pilot:
            break
        if len(proof) % 500 == 0:
            print(len(proof), flush=True)
if args.restore_only:
    print(f'Libri{n}Mix noise available for all {len(cuts)} mixtures.', flush=True)
    sys.exit(0)
if args.pilot:
    assert len(proof) == 1
else:
    assert set(proof) == set(rows)
report = dict(mixtures=len(proof), extended=sum(r['extended'] for r in proof.values()),
              noise_sources=len(verified_sources), published_csv_blob=meta['sha'], recipe_commit=recipe_commit,
              raw_wham_manifest_sha256=sha(origin), cutset_sha256=sha(reference),
              diarizer_input_receipts_sha256=sha(folder/'recordings.json'), rows=proof)
name = f'dicow-libri{n}-both-waveforms' + ('-pilot' if args.pilot else '') + '.json'
output = base/'evidence/inputs'/name
pending = output.with_suffix('.pending')
pending.write_text(json.dumps(report, indent=2) + '\n')
pending.replace(output)
print(name, report['mixtures'], report['extended'], flush=True)
