"""Archive evaluated RSL downloads with byte-exact original RIFF reconstruction."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import time
import fcntl

import numpy as np
import soundfile as sf

from evaluation.io import digest

RELEASE=Path('data_external/rsl2019/RSL2019/test_data')
RESULTS=Path('results/metrics/phasecoder_rsl_test')


def envelope(data):
    if data[:4]!=b'RIFF' or data[8:12]!=b'WAVE':
        raise ValueError('Expected standard little-endian RIFF')
    offset=12
    while offset+8<=len(data):
        key=data[offset:offset+4]
        length=struct.unpack_from('<I',data,offset+4)[0]
        start=offset+8
        if key==b'data':
            if start+length>len(data):raise ValueError('Truncated WAV')
            return data[:start],data[start:start+length],data[start+length:]
        offset=start+length+(length%2)
    raise ValueError('No data chunk')


def reconstruct(metadata,flac):
    a,rate=sf.read(flac,dtype='int16',always_2d=True)
    if rate!=metadata['sample_rate'] or list(a.shape)!=metadata['shape'] or digest(flac)!=metadata['flac_sha256']:
        raise ValueError('Lossless cached audio corrupted')
    data=base64.b64decode(metadata['prefix'])+a.astype('<i2',copy=False).tobytes()+base64.b64decode(metadata['suffix'])
    if hashlib.sha256(data).hexdigest()!=metadata['original_sha256']:
        raise ValueError('Original RIFF hash mismatch')
    return data


def store(path):
    prediction=json.loads((RESULTS/path.stem/'complete.json').read_text())
    if path.is_symlink() or path.parent!=RELEASE or digest(path)!=prediction['input_sha256']:
        raise ValueError('Only a verified, processed public release cache may be packed')
    data=path.read_bytes()
    header,pcm,tail=envelope(data)
    x,rate=sf.read(path,dtype='int16',always_2d=True)
    if np.asarray(x,dtype='<i2').tobytes()!=pcm:
        raise ValueError('Unknown packing. Leave original PCM file intact')
    file=path.with_suffix('.flac')
    tmp=file.with_suffix('.partial')
    sf.write(tmp,x,rate,format='FLAC',subtype='PCM_16')
    temp_meta=dict(original_sha256=prediction['input_sha256'],flac_sha256=digest(tmp),sample_rate=rate,
                   shape=list(x.shape),prefix=base64.b64encode(header).decode(),suffix=base64.b64encode(tail).decode(),
                   source_member=prediction['input'],original_bytes=len(data),flac_bytes=tmp.stat().st_size)
    if reconstruct(temp_meta,tmp)!=data:
        raise ValueError('Byte-level round trip failed')
    tmp.replace(file)
    meta=path.with_suffix('.riff.json')
    pending=meta.with_suffix('.tmp')
    pending.write_text(json.dumps(temp_meta,indent=2)+'\n');pending.replace(meta)
    if digest(path)!=temp_meta['original_sha256']:raise ValueError('Concurrent input replacement')
    path.unlink()
    return temp_meta


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    RELEASE.mkdir(exist_ok=True,parents=True)
    with (RELEASE/'cache.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.restore:
            for meta in RELEASE.glob('*.riff.json'):
                wav=meta.with_suffix('').with_suffix('.wav')
                receipt=json.loads(meta.read_text())
                if wav.exists():
                    if digest(wav)!=receipt['original_sha256']:raise ValueError('Changed existing WAV')
                    continue
                blob=reconstruct(receipt,wav.with_suffix('.flac'))
                tmp=wav.with_suffix('.restoring');tmp.write_bytes(blob);tmp.replace(wav)
            return
        while True:
            for path in sorted(RELEASE.glob('*.wav')):
                if (RESULTS/path.stem/'complete.json').exists():
                    saved=store(path)
                    print(path.name,saved['original_bytes'],saved['flac_bytes'],flush=True)
            if not args.watch or (RESULTS/'whole_test_directory.json').exists():
                return
            time.sleep(20)


if __name__=='__main__':main()
