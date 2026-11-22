"""Acquire original public source inventories and REVERB noise, without a speech subset.

LibriSpeech audio remains remote; all original utterances are indexed before training.
Only noise and documentation from the official REVERB tool archives are extracted.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import fsspec
import pyarrow.parquet as pq
import requests

ROOT = Path('data_external/spatialnet_original')
REPO = 'openslr/librispeech_asr'
REVISION = '71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def index_shard(entry):
    name = entry['path']
    output = ROOT/'inventory'/Path(name).with_suffix('.json')
    if output.exists():
        saved = json.loads(output.read_text())
        assert saved['revision'] == REVISION and saved['remote'] == entry
        return saved
    url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}'
    with fsspec.open(url, block_size=65536, cache_type='readahead') as source:
        parquet = pq.ParquetFile(source)
        rows = parquet.read(columns=['id', 'speaker_id', 'chapter_id']).to_pylist()
    result = dict(revision=REVISION, remote=entry, rows=rows)
    write(output, result)
    print(json.dumps(dict(indexed=name, utterances=len(rows))), flush=True)
    return result


def speech_inventory():
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}',
        params=dict(recursive='true', limit=1000), timeout=60)
    response.raise_for_status()
    entries = [e for e in response.json() if any(e['path'].startswith(f'clean/train.{n}/')
        for n in [100, 360]) and e['path'].endswith('.parquet')]
    assert len(entries) == 62
    write(ROOT/'remote_tree.json', entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        shards = list(pool.map(index_shard, entries))
    rows = []
    for subset, expected, speakers_expected in [('100', 28539, 251), ('360', 104014, 921)]:
        offset = 0
        selected = sorted((s for s in shards if s['remote']['path'].startswith(f'clean/train.{subset}/')),
            key=lambda s:s['remote']['path'])
        speakers = sorted({str(r['speaker_id']) for s in selected for r in s['rows']})
        assert len(speakers) == speakers_expected
        # Preserve Path.sort() string ordering in the author's split logic.
        heldout = set(speakers[-(20 if subset == '100' else 50):])
        for shard in selected:
            for local, row in enumerate(shard['rows']):
                rows.append(dict(row, subset=f'train-clean-{subset}', viewer_split=f'train.{subset}',
                    viewer_row=offset+local, shard=shard['remote']['path'], shard_row=local,
                    role='dev' if str(row['speaker_id']) in heldout else 'train'))
            offset += len(shard['rows'])
        assert offset == expected, (subset, offset)
    ids = [r['id'] for r in rows]
    assert len(ids) == len(set(ids)) == 132553
    train = {r['speaker_id'] for r in rows if r['role'] == 'train'}
    dev = {r['speaker_id'] for r in rows if r['role'] == 'dev'}
    assert not train & dev
    result = dict(repository=REPO, revision=REVISION, utterances=len(rows),
        train_speakers=len(train), dev_speakers=len(dev),
        source='Entire original train-clean-100 + train-clean-360; no audio subset', rows=rows)
    write(ROOT/'librispeech_inventory.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}), flush=True)


def noise_archive(name):
    output = ROOT/'reverb'/f'{name}.receipt.json'
    if output.exists():
        saved = json.loads(output.read_text())
        for row in saved['files']:
            assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
        return
    url = f'https://reverb2014.audiolabs-erlangen.de/tools/{name}.tgz'
    response = requests.get(url, stream=True, timeout=(30, 90))
    response.raise_for_status()
    archive = ROOT/'reverb'/f'{name}.tgz.partial'
    archive.parent.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256()
    with archive.open('wb') as sink:
        for block in response.iter_content(1024**2):
            checksum.update(block); sink.write(block)
    files = []
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            path = PurePosixPath(member.name)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe archive member')
            if not member.isfile() or ('NOISE' not in path.parts and 'readme' not in path.name.lower()):
                continue
            target = ROOT/'reverb'/path
            target.parent.mkdir(parents=True, exist_ok=True)
            content = source.extractfile(member).read()
            if target.exists() and target.read_bytes() != content:
                raise ValueError('Refusing to overwrite changed extracted asset')
            target.write_bytes(content)
            files.append(dict(path=str(target), bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
    assert any('/NOISE/' in r['path'] for r in files)
    write(output, dict(url=url, archive_sha256=checksum.hexdigest(), archive_bytes=archive.stat().st_size,
        extraction='Only original NOISE files and readme; complete archive SHA retained', files=files))
    archive.unlink()  # Verified extracted noise remains, archive is re-downloadable.
    print(json.dumps(dict(noise_archive=name, files=len(files))), flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = [pool.submit(speech_inventory)] + [pool.submit(noise_archive, f'reverb_tools_for_Generate_{name}')
            for name in ['mcTrainData', 'SimData']]
        for task in work:
            task.result()


if __name__ == '__main__':
    main()
