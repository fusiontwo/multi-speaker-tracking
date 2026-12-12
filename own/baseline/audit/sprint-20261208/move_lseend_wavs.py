"""Retain closed 8 kHz LS-EEND inputs at their original Kaldi paths on the approved volume."""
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
sys.path.insert(0,str(HERE))
from move_closed_nemo import digest, write
from move_nemo_captures import MOUNT, move_closed_file, private_directory

ROOT = HERE.parents[1]/'.artifacts/outputs/lseend-paperfaithful-20261202'
ARMS = ('A', 'B', 'dither/draw1', 'dither/draw2', 'dither/draw3')


def inputs():
    for arm in ARMS:
        for split in ('dev','test'):
            folder = ROOT/arm/f'data-{split}'
            prep = folder/'prepare.json'
            spec = json.loads(prep.read_bytes())
            scp = dict(line.split(maxsplit=1) for line in (folder/'wav.scp').read_text().splitlines())
            assert spec['split'] == split and len(scp) == spec['recordings'] == len(spec['records'])
            assert set(scp) == {r['uid'] for r in spec['records']}
            for row in spec['records']:
                uid = row['uid']
                source = folder/f'{uid}.wav'
                assert source.samefile(scp[uid]) and source.parent==folder
                yield source, Path(scp[uid]), row, str(prep.relative_to(ROOT))


def read_pcm(path, row):
    with wave.open(str(path),'rb') as wav:
        assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getnframes()) == (8000,1,2,row['frames_8k'])
        pcm = hashlib.sha256()
        frames = 0
        while chunk := wav.readframes(256*1024):
            pcm.update(chunk)
            frames += len(chunk)//2
        assert frames == row['frames_8k'] and pcm.hexdigest() == row['pcm_sha256']


def main(move):
    dest = MOUNT/'baseline-lseend-8khz-20261209'
    if move:
        volume = subprocess.check_output(['findmnt','-nro','UUID,FSTYPE','-M',str(MOUNT)],text=True).split()
        if volume != ['1897C4D00B061E53','ntfs3'] or os.statvfs(MOUNT).f_flag & os.ST_RDONLY:
            raise RuntimeError('Expected writable archive volume')
        private_directory(dest)
    before = shutil.disk_usage(ROOT).free
    rows, manifests, distinct = [], {}, {}
    for source, kaldi_path, row, prep in inputs():
        expected = row['wav_8k_sha256']
        assert len(expected)==64 and all(c in '0123456789abcdef' for c in expected)
        target = dest/(expected+'.wav')
        if move:
            size = move_closed_file(source, target, expected)
            assert kaldi_path.samefile(target)
        else:
            assert digest(source)==expected
            size = source.stat().st_size
        read_pcm(kaldi_path,row)
        if prep not in manifests:
            manifests[prep] = digest(ROOT/prep)
        distinct[expected] = size
        rows.append(dict(file=str(source.relative_to(ROOT)),wav_sha256=expected,pcm_sha256=row['pcm_sha256'],
                         bytes=size,frames=row['frames_8k']))
    assert len(rows)==170 and len(distinct)==136 and len(manifests)==10
    record = dict(source=str(ROOT),destination=str(dest),prepare_manifests=manifests,files=rows,
                  logical_bytes=sum(r['bytes'] for r in rows),unique_bytes=sum(distinct.values()))
    if move:
        path = HERE/'lseend-wavs-move.json'
        if path.exists():
            assert json.loads(path.read_bytes())['files']==rows
        else:
            write(path,dict(**record,source_free_before=before,source_free_after=shutil.disk_usage(ROOT).free,
                            destination_free=shutil.disk_usage(dest).free))
    print(len(rows),len(distinct),record['logical_bytes'],record['unique_bytes'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('inventory','move'))
    action=parser.parse_args().action
    with (ROOT/'.closed-input-transfer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(action=='move')
