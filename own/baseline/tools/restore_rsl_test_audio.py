"""Recover the complete RSL2019 test WAVs and compare to the verified Zenodo archive."""
import argparse
import base64
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf


base=Path(__file__).resolve().parents[1]
dest=(base/'.artifacts').resolve()/'data/rsl2019-origin'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def restore(row,source):
    name=Path(row['member']).name
    wav=dest/name
    flac=source/wav.with_suffix('.flac').name
    header=source/wav.with_suffix('.riff.json').name
    fmt=json.loads(header.read_bytes())
    assert fmt['source_member']==row['member'] and fmt['original_sha256']==row['sha256']
    assert fmt['original_bytes']==row['bytes'] and sha(flac)==fmt['flac_sha256']
    if not wav.exists():
        with NamedTemporaryFile(dir=dest,prefix=wav.name+'.',suffix='.pending',delete=False) as out:
            temp=Path(out.name)
            try:
                out.write(base64.b64decode(fmt['prefix'],validate=True))
                with sf.SoundFile(flac) as audio:
                    assert (audio.frames,audio.channels,audio.samplerate,audio.subtype)==(
                        row['frames'],row['channels'],row['sample_rate'],'PCM_16')
                    for block in audio.blocks(blocksize=65536,dtype='int16',always_2d=True):
                        out.write(block.astype('<i2',copy=False).tobytes())
                out.write(base64.b64decode(fmt['suffix'],validate=True))
                out.flush()
                assert temp.stat().st_size==row['bytes'] and sha(temp)==row['sha256']
                temp.replace(wav)
            finally:
                temp.unlink(missing_ok=True)
    assert wav.stat().st_size==row['bytes'] and sha(wav)==row['sha256']
    return dict(member=row['member'],bytes=row['bytes'],wav_sha256=row['sha256'],
                flac_sha256=fmt['flac_sha256'],riff_sha256=sha(header))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('flac_directory',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    manifest=dest/'manifest.json'
    corpus=json.loads(manifest.read_bytes())
    expected='068678d948cc71eb98fb5ffa2e750ababa3c38ab6a4a64f2d68720d67323a762'
    assert corpus['archive_sha256']==expected and corpus['archive_md5']=='dd52ddd1fd51211cbe4919e9ecf7b401'
    count=1 if args.pilot else 80
    files=corpus['files']
    assert len(files)==len({r['member'] for r in files})==80
    rows=[]
    with (dest/'.wav-restore.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for row in files[:count]:
            rows.append(restore(row,args.flac_directory))
            print(len(rows),row['member'],flush=True)
        if not args.pilot:
            total=sum(r['bytes'] for r in rows)
            receipt=dict(archive_sha256=expected,archive_manifest_sha256=sha(manifest),files=rows,bytes=total,
                         scope='Only original PCM and RIFF metadata used. Every WAV file matched its independently acquired archive member.')
            out=base/'evidence/inputs/rsl-test-restored-wavs.json'
            temp=out.with_suffix('.pending')
            temp.write_text(json.dumps(receipt,indent=2)+'\n')
            temp.replace(out)
