"""Restore the publisher's bit-exact VoxConverse WAVs from the verified lossless inputs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import struct

import soundfile as sf


base = Path(__file__).resolve().parents[1]
dataset = (base / '.artifacts').resolve() / 'data/voxconverse'
proof = base / 'evidence/inputs/voxconverse-original-pcm.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def restore(uid, row, target):
    flac = dataset / 'audio' / (uid + '.flac')
    assert sha(flac) == row['inference_flac_sha256']
    if target.is_file():
        assert sha(target) == row['original_wav_sha256']
        return
    # The released mono WAVs carry the FFmpeg writer tag between fmt and data.
    file_size = 2 * row['frames']
    fmt = struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, 1, 16000, 32000, 2, 16)
    info = b'LIST' + struct.pack('<I', 26) + b'INFOISFT' + struct.pack('<I', 14) + b'Lavf58.29.100\0'
    header = b'WAVE' + fmt + info + b'data' + struct.pack('<I', file_size)
    pending = target.with_suffix('.pending')
    with sf.SoundFile(flac) as source, pending.open('wb') as out:
        assert source.channels == 1 and source.samplerate == 16000 and source.subtype == 'PCM_16'
        assert source.frames == row['frames']
        out.write(b'RIFF' + struct.pack('<I', len(header) + file_size) + header)
        pcm = hashlib.sha256()
        for block in source.blocks(blocksize=65536, dtype='int16'):
            data = block.astype('<i2', copy=False).tobytes()
            pcm.update(data)
            out.write(data)
    assert pcm.hexdigest() == row['original_pcm_sha256'] == row['inference_pcm_sha256']
    assert sha(pending) == row['original_wav_sha256'], uid
    pending.replace(target)


def main(pilot):
    origin = json.loads(proof.read_bytes())
    rows = origin['recordings']
    assert origin['archive_md5'] == '834558bbd9b1ffd2d4893181556ceddd'
    assert origin['files'] == len(rows) == 232 and origin['different_sample_values'] == 0
    folder = dataset / 'published-wav'
    folder.mkdir(exist_ok=True)
    with (folder / '.restore.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        selected = sorted(rows, key=lambda uid: rows[uid]['frames'])[:2] if pilot else sorted(rows)
        required = sum(2 * rows[uid]['frames'] + 78 for uid in selected if not (folder / (uid + '.wav')).exists())
        if shutil.disk_usage(folder).free < required:
            raise OSError(f'Insufficient space for {required} more bytes at {folder}')
        for uid in selected:
            restore(uid, rows[uid], folder / (uid + '.wav'))
        result = dict(recordings=len(selected), archive_sha256=origin['archive_sha256'],
                      original_member_checksums_sha256=sha(proof), files={uid:rows[uid]['original_wav_sha256'] for uid in selected},
                      wav_bytes=sum((folder/(uid+'.wav')).stat().st_size for uid in selected))
        receipt = folder / ('pilot.json' if pilot else 'verified.json')
        tmp = receipt.with_suffix('.pending')
        tmp.write_text(json.dumps(result, indent=2) + '\n')
        tmp.replace(receipt)
        if not pilot:
            target = proof.with_name('voxconverse-publisher-wavs.json')
            pending = target.with_suffix('.pending')
            pending.write_bytes(receipt.read_bytes())
            pending.replace(target)
        print(result['recordings'], 'publisher WAVs verified,', result['wav_bytes'], 'bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='Restore and verify the two shortest recordings.')
    main(parser.parse_args().pilot)
