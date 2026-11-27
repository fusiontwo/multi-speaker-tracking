"""Restore the 43 verified RAMC recordings after loss of the volatile audio cache."""
import argparse
import fcntl
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf

from verify_audio_archive import OrderedRanges

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def restore(archive=None):
    corpus = root / 'data/diarization-benchmarks/ramc'
    manifest = json.loads((corpus / 'manifest.json').read_bytes())
    origin = json.loads((corpus / 'origin.json').read_bytes())
    dist = json.loads((base / 'locks/ramc-audio.json').read_bytes())
    rows = {r['uid']: r for r in manifest}
    expected = {u + ext: r[key] for u, r in rows.items() for ext, key in
                (('.wav', 'original_wav_sha256'), ('.txt', 'original_txt_sha256'))}
    assert len(rows) == 43 and expected == origin['files']
    package, = dist['files']
    asset = package['lfs']
    url = f"https://huggingface.co/datasets/{dist['id']}/resolve/{dist['sha']}/{package['rfilename']}"
    folder = root / 'data/ramc'
    audio = folder / 'audio'
    transcripts = folder / 'transcripts'
    audio.mkdir(exist_ok=True)
    transcripts.mkdir(exist_ok=True)
    out = root / 'outputs/ramc-restored-test'
    out.mkdir(exist_ok=True)
    with (out / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        finished = out / 'completed.json'
        if finished.is_file() and all(Path(r['file']).is_file() and
                                      (transcripts / (r['uid']+'.txt')).is_file() for r in manifest):
            for row in manifest:
                assert digest(Path(row['file'])) == row['sha256']
                assert digest(transcripts / (row['uid']+'.txt')) == row['original_txt_sha256']
            assert json.loads(finished.read_bytes())['distribution_sha256'] == asset['sha256']
            return
        if archive:
            assert archive.stat().st_size==asset['size'] and digest(archive)==asset['sha256']
            remote=None
            source=archive.open('rb')
        else:
            remote=OrderedRanges(url,asset['size'],block_bytes=8<<20,workers=4)
            source=io.BufferedReader(remote,1<<20)
        restored = {}
        try:
            with source as stream:
                with tarfile.open(fileobj=stream, mode='r|gz') as tar:
                    for member in tar:
                        name = Path(member.name).name
                        if not member.isfile() or name not in expected:
                            continue
                        raw = tar.extractfile(member).read()
                        assert name not in restored and hashlib.sha256(raw).hexdigest() == expected[name]
                        uid = Path(name).stem
                        row = rows[uid]
                        if name.endswith('.wav'):
                            target = Path(row['file'])
                            assert target == audio / (uid + '.flac')
                            if not target.is_file():
                                pcm, rate = sf.read(io.BytesIO(raw), dtype='int16')
                                assert rate == 16000 and pcm.shape == (row['frames'],)
                                temp = target.with_suffix('.partial')
                                sf.write(temp, pcm, rate, format='FLAC', subtype='PCM_16')
                                decoded, rate = sf.read(temp, dtype='int16')
                                assert rate == 16000 and np.array_equal(decoded, pcm)
                                assert digest(temp) == row['sha256'], f'FLAC encoding mismatch for {uid}'
                                temp.replace(target)
                            assert digest(target) == row['sha256']
                        else:
                            target = transcripts / name
                            if not target.is_file():
                                temp = target.with_suffix('.partial')
                                temp.write_bytes(raw)
                                temp.replace(target)
                            assert digest(target) == row['original_txt_sha256']
                        restored[name] = digest(target)
                        print(len(restored), name, restored[name], flush=True)
                while stream.read(1<<20):
                    pass
        finally:
            if remote is not None:
                remote.pool.shutdown()
        distribution_sha256=remote.sha.hexdigest() if remote is not None else digest(archive)
        assert set(restored) == set(expected) and distribution_sha256 == asset['sha256']
        receipt = dict(distribution_sha256=distribution_sha256,verified_local_archive=str(archive) if archive else None, url=url, bytes=asset['size'],
                       original_archive_sha256=origin['archive_sha256'], origin_receipt_sha256=digest(corpus/'origin.json'),
                       manifest_sha256=digest(corpus/'manifest.json'), libsndfile=sf.__libsndfile_version__,
                       restored_sha256=restored, scope='Original test waveforms and transcripts only.')
        pending = finished.with_suffix('.pending')
        pending.write_text(json.dumps(receipt, indent=2)+'\n')
        pending.replace(finished)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='Optional local copy of the exact pinned publisher distribution.')
    restore(parser.parse_args().archive)
