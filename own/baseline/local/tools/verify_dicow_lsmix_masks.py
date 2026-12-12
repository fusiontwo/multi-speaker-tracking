"""Check independently inferred DiariZen RTTMs against the ordered one-speaker evaluation inputs."""
import argparse
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(count):
    source = root / 'data/libri-verified'
    original = json.loads((base / 'evidence/inputs/librispeech-test-clean.json').read_bytes())
    reference = root / 'data/manifests/librispeechmix/librispeechmix_cutset_test-clean-1mix.jsonl.gz'
    with gzip.open(reference, 'rt') as stream:
        cuts = [json.loads(line) for line in stream]
    assert len(cuts) == 2620 and 0 < count <= len(cuts)
    reference_hash = sha(reference)
    commands, records, folders = [], [], []
    for installation, name in [('diarizen-gpu', 'dicow-masks-lsmix-1'),
                               ('diarizen-independent', 'dicow-independent-masks-lsmix-1')]:
        folder = root / 'outputs' / name
        command = json.loads((folder / 'command.json').read_bytes())
        assert command['input_cutset_sha256'] == reference_hash
        assert command['command'] == [str(root / 'env' / installation / 'bin/python'),
                                      str(base / 'recipes/dicow_mixture_masks.py'), str(reference),
                                      str(folder), '--expected', '2620', '--worker']
        with (folder / 'recordings.jsonl').open() as stream:
            records.append([json.loads(line) for line in islice(stream, count)])
        assert len(records[-1]) == count
        commands.append(command)
        folders.append(folder)
    rows = []
    for cut, a, b in zip(cuts[:count], *records, strict=True):
        assert cut['type'] == 'MonoCut'
        uid = cut['recording']['id']
        assert uid == a['uri'] == b['uri'] and cut['id'] == a['cut_id'] == b['cut_id']
        audio, = cut['recording']['sources']
        assert audio['type'] == 'file' and audio['channels'] == [0]
        path = Path(audio['source'])
        assert sha(path) == original['files'][str(path.relative_to(source))] == a['input_sha256'] == b['input_sha256']
        primary, independent = [d / (uid + '.rttm') for d in folders]
        assert not primary.samefile(independent)
        for rttm, record in [(primary, a), (independent, b)]:
            assert sha(rttm) == record['output_sha256']
            for line in rttm.read_text().splitlines():
                fields = line.split()
                assert fields[:2] == ['SPEAKER', uid] and float(fields[4]) > 0
        rows.append(dict(cut=cut['id'], uid=uid, flac_sha256=a['input_sha256'],
                         rttm_sha256=[a['output_sha256'], b['output_sha256']]))
    assert len({r['uid'] for r in rows}) == count
    report = dict(count=count, total=len(cuts), source_archive_sha256=original['archive_sha256'],
                  commands=commands, identical_rttms=sum(r['rttm_sha256'][0] == r['rttm_sha256'][1] for r in rows),
                  rows=rows, scope='Independent speaker segmentation from the original FLACs. ASR is evaluated separately.')
    dest = base / 'evidence/inputs' / f'dicow-lsmix1-mask-pair-{count}.json'
    tmp = dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report, indent=2) + '\n')
    tmp.replace(dest)
    print(count, report['identical_rttms'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', required=True, type=int)
    verify(parser.parse_args().count)
