"""Retain inactive baseline inputs on the private archive volume and verify their original loaders."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from move_closed_nemo import digest, write
from move_nemo_captures import MOUNT, move_closed_file, private_directory

ROOT = HERE.parents[1]
ART = ROOT / '.artifacts'
GRANITE = ART / 'outputs/phasecoder-llm-20261202'
REVISION = '4ac2f02f413c6169ae8c0ccc217115a366e552d7'


def granite_inputs(retain):
    from safetensors import safe_open
    import torch

    source = GRANITE/'model/granite-speech-3.3-2b@4ac2f02f'
    view = GRANITE/'model/granite-speech-view-no-adapter'
    access = GRANITE/'access'
    api = json.loads((access/'granite-speech-3.3-2b-api.json').read_bytes())
    assert (api['id'], api['sha']) == ('ibm-granite/granite-speech-3.3-2b', REVISION)
    index = source/'model.safetensors.index.json'
    assert index.read_bytes() == (access/index.name).read_bytes() and index.samefile(view/index.name)
    mapping = json.loads(index.read_bytes())['weight_map']
    tree = {row['path']: row for row in json.loads((access/'granite-tree.json').read_bytes())}
    for name in sorted(set(mapping.values()) | {'adapter_model.safetensors'}):
        metadata = tree[name]
        assert metadata['size'] == metadata['lfs']['size']
        path = source/name
        row = retain(path, metadata['lfs']['oid'], metadata['size'])
        # Read through the no-adapter view used by the original loader.
        if name != 'adapter_model.safetensors':
            assert (view/name).samefile(path)
            path = view/name
        with safe_open(path, framework='pt', device='cpu') as storage:
            keys = storage.keys()
            if name == 'adapter_model.safetensors':
                assert keys and all('lora_' in k for k in keys)
            else:
                assert set(keys) == {k for k, v in mapping.items() if v == name}
            sample = storage.get_slice(keys[0])
            shape = sample.get_shape()
            value = sample[tuple(slice(0, 1) for _ in shape)].reshape(-1)
            assert value.numel() == 1 and torch.isfinite(value).all()
            row['loader'] = dict(tensors=len(keys), sample_key=keys[0], sample_shape=shape,
                                 sample_value=float(value.item()))
        yield name, row


def ali_inputs(retain):
    archive = HERE.parent/'reaudit-diarizen/out/alimeeting_archive_hashes.json'
    records = json.loads(archive.read_bytes())
    proof = json.loads((ROOT/'evidence/inputs/alimeeting-microphone1.json').read_bytes())
    source = ART/'data/alimeeting-far-8ch'
    assert len(records) == len(proof['files']) == len(list(source.glob('*.wav'))) == 20
    for member, row in sorted(records.items()):
        name = Path(member).name
        path = source/name
        entry = proof['files']['far/'+path.with_suffix('.flac').name]
        assert entry['member'] == member and entry['original_wav_sha256'] == row['sha256']
        retained = retain(path, row['sha256'], path.stat().st_size)
        pcm = hashlib.sha256()
        channel = hashlib.sha256()
        with wave.open(str(path), 'rb') as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 8, 2)
            assert wav.getnframes()*16 == row['data_bytes'] == entry['frames']*16
            while chunk := wav.readframes(65536):
                pcm.update(chunk)
                channel.update(memoryview(chunk).cast('H')[::8].tobytes())
        assert pcm.hexdigest() == row['pcm_sha256'] == entry['multichannel_pcm_sha256']
        assert channel.hexdigest() == row['channel0_sha256'] == entry['selected_pcm_sha256']
        retained['loader'] = dict(frames=entry['frames'], pcm_sha256=pcm.hexdigest(),
                                  selected_pcm_sha256=channel.hexdigest())
        yield path.name, retained


def run(kind, move):
    dest = MOUNT/f'baseline-{kind}-20261209'
    if move:
        mount = subprocess.check_output(['findmnt','-nro','UUID,FSTYPE','-M',str(MOUNT)],text=True).split()
        if mount != ['1897C4D00B061E53','ntfs3'] or os.statvfs(MOUNT).f_flag & os.ST_RDONLY:
            raise RuntimeError('Expected writable archive volume')
        private_directory(dest)
    before = shutil.disk_usage(ART).free
    def retain(path, expected, size):
        target = dest/path.name
        if move:
            assert move_closed_file(path, target, expected) == size
            assert path.samefile(target)
        else:
            assert path.stat().st_size == size and digest(path) == expected
        return dict(source=str(path), destination=str(target), bytes=size, sha256=expected)

    inputs = granite_inputs if kind == 'granite' else ali_inputs
    items = dict(inputs(retain))
    total = sum(i['bytes'] for i in items.values())
    if move:
        receipt = HERE/f'{kind}-move.json'
        if receipt.exists():
            assert json.loads(receipt.read_bytes())['files'] == items
        else:
            write(receipt,dict(files=items, logical_bytes=total, source_free_before=before,
                               source_free_after=shutil.disk_usage(ART).free, destination_free=shutil.disk_usage(dest).free))
    print(kind, len(items), total, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('granite','alimeeting-far'))
    parser.add_argument('action', choices=('inventory','move'))
    args = parser.parse_args()
    with (ART/f'.closed-{args.kind}-transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.kind, args.action == 'move')
