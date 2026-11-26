"""Compare two executions of the authors' four-worker LibriSpeechMix preparation with the frozen inference inputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import UUID

from dicow_runs import base, cuts, root
from native_speaker_batches import speaker_pairs

source = root / 'src/lhotse-butf'
sys.path.insert(0, str(source))
from lhotse.recipes.librispeechmix import prepare_librispeechmix


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def per_cut(rows):
    values = {}
    for row in rows:
        for track in row.get('tracks', []):
            cut = track['cut']
            if cut['type'] == 'PaddingCut':
                assert UUID(cut['id']).version == 4
                cut = dict(cut)
                del cut['id']
                track['cut'] = cut
        assert row['id'] not in values
        values[row['id']] = digest(row)
    return values


def summarize(rows):
    pairs = speaker_pairs(rows)
    return dict(ordered_ids=[r['id'] for r in rows], pairs=pairs, content=per_cut(rows))


def compare(first, second):
    assert first['content'] == second['content']
    a, b = first['pairs'], second['pairs']
    assert len(a) == len(b)
    return dict(identical_cut_contents=len(first['content']),
                same_cut_positions=sum(x == y for x, y in zip(first['ordered_ids'], second['ordered_ids'])),
                same_batch_positions=sum(x == y for x, y in zip(a, b)),
                same_ordered_pairs_anywhere=len(set(a) & set(b)))


def main():
    assert Path(sys.modules['lhotse'].__file__).resolve().is_relative_to(source)
    locks = json.loads((base/'locks/sources.json').read_bytes())
    for key in ('lhotse-butf', 'mt-asr-data-prep'):
        commit = subprocess.check_output(['git', '-C', root/'src'/key, 'rev-parse', 'HEAD'], text=True).strip()
        assert commit == locks[key]['commit']
    script = root/'src/mt-asr-data-prep/dataset_scripts/prepare_librispeechmix.sh'
    assert '--num-jobs 4' in script.read_text()
    libre = root/'data/manifests/librispeech'
    metadata = root/'data/dicow-mixture-metadata/librispeechmix/list'
    locked = json.loads((base/'locks/librispeechmix-test.json').read_bytes())
    for item in locked['files']:
        content = (metadata/Path(item['path']).name).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest() == item['sha']
    releases = {}
    with TemporaryDirectory(dir=root/'staging') as work:
        for label in ('four_workers_a', 'four_workers_b'):
            output = Path(work)/label
            prepare_librispeechmix(libre, metadata, output, num_jobs=4)
            releases[label] = output
        releases['frozen_inference'] = root/'data/manifests/librispeechmix'
        records = {}
        for number in (1, 2, 3):
            part = f'test-clean-{number}mix'
            name = f'librispeechmix_cutset_{part}.jsonl.gz'
            runs = {k: summarize(cuts(folder/name)) for k, folder in releases.items()}
            official_ids = {json.loads(line)['id'].rsplit('/', 1)[-1] for line in (metadata/(part+'.jsonl')).read_text().splitlines()}
            assert len(official_ids) == 2620 and official_ids == runs['frozen_inference']['content'].keys()
            records[part] = dict(
                cuts=len(official_ids), batches=len(runs['frozen_inference']['pairs']),
                preparations={key:dict(manifest_sha256=hashlib.sha256((releases[key]/name).read_bytes()).hexdigest(),
                                       cut_order_sha256=digest(run['ordered_ids']), batch_order_sha256=digest(run['pairs']),
                                       per_cut_content_sha256=digest(run['content']), first_four=run['ordered_ids'][:4])
                              for key, run in runs.items()},
                generated_pair=compare(runs['four_workers_a'],runs['four_workers_b']),
                frozen_vs_a=compare(runs['frozen_inference'],runs['four_workers_a']),
                frozen_vs_b=compare(runs['frozen_inference'],runs['four_workers_b']))
            print(part, records[part]['generated_pair'], flush=True)
    evidence = dict(python=sys.executable,source_commits={k:locks[k]['commit'] for k in ('lhotse-butf','mt-asr-data-prep')},
                    script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),workers=4,
                    comparison='All cut fields except random UUIDs assigned to PaddingCut objects.',datasets=records)
    path = base/'evidence/inputs/dicow-librispeechmix-preparation-order.json'
    try:
        stream = path.open('x')
    except FileExistsError:
        stream = NamedTemporaryFile(mode='w', dir=root/'staging', prefix='dicow-preparation-order-', suffix='.json', delete=False)
    with stream:
        stream.write(json.dumps(evidence, indent=2)+'\n')
    print('Preparation comparison:', stream.name)


if __name__ == '__main__':
    main()
