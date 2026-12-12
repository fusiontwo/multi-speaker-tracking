"""Reconstruct and verify both AVA clipping protocols against the same decoded video samples."""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf


base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
corpus=root/'data/ava-avd'
report=base/'evidence/inputs/ava-clipping-pcm.json'
cache=Path('/dev/shm') / f'speech-ava-author-bounds-{os.getuid()}'
cache.mkdir(exist_ok=True,mode=0o700)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(path):
    rows=json.loads(path.read_text())
    records={r['uid']:r for r in rows}
    assert len(records)==len(rows)==54
    return records


early=manifest(corpus/'manifest.json')
fixed=manifest(corpus/'fixed-window/manifest.json')
assert set(early)==set(fixed)
with (root/'staging/ava-clipping-pcm.lock').open('a') as handle:
    fcntl.flock(handle,fcntl.LOCK_EX)
    published=json.loads(report.read_text()) if report.exists() else {'libsndfile':sf.__libsndfile_version__,'rows':{}}
    for uid in sorted(early):
        row,anchor=early[uid],fixed[uid]
        assert row['source_url']==anchor['source_url'] and row['source_etag']==anchor['source_etag']
        source=Path(row['file'])
        basis=Path(anchor['file'])
        assert source.parent==corpus and basis.parent==corpus/'fixed-window' and not basis.is_symlink()
        assert digest(basis)==anchor['sha256']
        first=int(row['offset']*16000)
        second=int(anchor['offset']*16000)
        start=max(first,second)
        end=min(first+row['frames'],second+anchor['frames'])
        assert end>start
        prior=published['rows'].get(uid)
        live=cache/source.name
        if source.is_symlink():
            assert source.readlink()==live and prior
        else:
            assert source.is_file() and source.stat().st_nlink==1
        with sf.SoundFile(basis) as audio:
            assert audio.samplerate==16000 and audio.channels==1 and audio.subtype=='PCM_16'
            audio.seek(start-second)
            common=audio.read(end-start,dtype='int16')
        if prior:
            prefix=base64.b64decode(prior['prefix_pcm_s16le_base64'],validate=True)
            suffix=base64.b64decode(prior['suffix_pcm_s16le_base64'],validate=True)
        else:
            assert digest(source)==row['sha256']
            pcm,rate=sf.read(source,dtype='int16')
            assert rate==16000 and len(pcm)==row['frames'] and np.array_equal(common,pcm[start-first:end-first])
            prefix=pcm[:start-first].astype('<i2').tobytes()
            suffix=pcm[end-first:].astype('<i2').tobytes()
        data=prefix+common.astype('<i2',copy=False).tobytes()+suffix
        assert len(data)==2*row['frames'] and hashlib.sha256(data).hexdigest()==row['pcm_sha256']
        if not live.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                restored=Path(work)/source.name
                sf.write(restored,np.frombuffer(data,dtype='<i2'),16000,subtype='PCM_16')
                assert digest(restored)==row['sha256']
                restored.replace(live)
        assert digest(live)==row['sha256']
        new=dict(fixed_flac_sha256=anchor['sha256'],author_flac_sha256=row['sha256'],author_pcm_sha256=row['pcm_sha256'],
                 first_author_sample=first,first_fixed_sample=second,common_samples=len(common),author_samples=row['frames'],
                 prefix_pcm_s16le_base64=base64.b64encode(prefix).decode(),suffix_pcm_s16le_base64=base64.b64encode(suffix).decode())
        assert prior is None or prior==new
        published['rows'][uid]=new
        tmp=report.with_suffix('.pending')
        tmp.write_text(json.dumps(published,indent=2)+'\n')
        tmp.replace(report)
        if not source.is_symlink():
            assert digest(source)==row['sha256']
            link=source.with_suffix('.cache-link')
            link.symlink_to(live)
            link.replace(source)
    rows=published['rows'].values()
    print(len(rows),'clips,',sum(v['common_samples'] for v in rows),'shared samples,',
          sum(v['author_samples']-v['common_samples'] for v in rows),'samples outside fixed bounds')
