"""Restore the AMI development headset WAVs from lossless audio and publisher-verified RIFF bytes."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import requests
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'
proof = inputs / 'ami-dev-ihm-wave-recovery.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def original_suffix(row, mirror, first):
    urls = [row['url'], f"https://huggingface.co/datasets/{mirror['mirror']}/resolve/{mirror['revision']}/"
                        + next(r['mirror_path'] for r in mirror['recordings'] if r['meeting']==row['session'])]
    end = row['official_bytes'] - 1
    for url in urls:
        try:
            with requests.get(url, headers={'Range':f'bytes={first}-{end}','Accept-Encoding':'identity'},
                              params={'part':first}, stream=True, timeout=(12,30)) as response:
                response.raise_for_status()
                if response.status_code==206 and response.headers.get('Content-Range')==f'bytes {first}-{end}/{end+1}':
                    data=response.content
                    if len(data)==end-first+1:
                        return data
        except requests.RequestException:
            continue
    raise OSError(f"Unable to retrieve publisher WAV metadata for {row['session']}")


def main(source, pilot):
    records = json.loads((inputs/'ami-both-ihm-edinburgh.json').read_bytes())
    rows = [r for r in records if r['split']=='dev']
    corpus = root/'data/ami-dev'
    files = {r['session']:r for r in json.loads((corpus/'manifest.json').read_bytes())}
    assert len(rows)==len(files)==18 and set(files)=={r['session'] for r in rows}
    mirror = json.loads((inputs/'ami-ihm-34-mirror.json').read_bytes())
    existing = json.loads(proof.read_bytes())['recordings'] if proof.is_file() else {}
    def restore(r):
        uid=r['session']
        entry=files[uid]
        target=corpus/entry['file']
        target.parent.mkdir(parents=True,exist_ok=True)
        f=source/(uid+'.flac')
        assert entry['sha256']==r['official_wav_sha256'] and entry['frames']==r['frames']
        size=r['frames']*2
        header=struct.pack('<4sI4s4sIHHIIHH4sI',b'RIFF',r['official_bytes']-8,b'WAVE',b'fmt ',16,1,1,
                           16000,32000,2,16,b'data',size)
        if uid in existing:
            suffix=bytes.fromhex(existing[uid]['suffix_hex'])
        elif target.is_file() and sha(target)==entry['sha256']:
            with target.open('rb') as stream:
                assert stream.read(44)==header
                stream.seek(44+size)
                suffix=stream.read()
        else:
            suffix=original_suffix(r,mirror,44+size) if r['official_bytes']>44+size else b''
        pcm=hashlib.sha256()
        with NamedTemporaryFile(dir=target.parent,delete=False,prefix='restore-',suffix='.pending') as output:
            temp=Path(output.name)
            try:
                output.write(header)
                with sf.SoundFile(f) as reader:
                    assert (reader.samplerate,reader.channels,reader.frames,reader.subtype)==(16000,1,r['frames'],'PCM_16')
                    for block in reader.blocks(blocksize=65536,dtype='int16'):
                        data=block.astype('<i2',copy=False).tobytes()
                        pcm.update(data)
                        output.write(data)
                output.write(suffix)
                output.flush()
                assert pcm.hexdigest()==r['official_pcm_sha256']
                assert temp.stat().st_size==r['official_bytes'] and sha(temp)==entry['sha256']
                if target.is_file():
                    assert sha(target)==entry['sha256']
                else:
                    temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        return uid,dict(input_flac_sha256=sha(f),pcm_sha256=pcm.hexdigest(),wav_sha256=entry['sha256'],
                        bytes=r['official_bytes'],suffix_hex=suffix.hex(),official_url=r['url'])
    if pilot:
        rows=[next(r for r in rows if r['session']==pilot)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        observations=dict(pool.map(restore,rows))
    dest=proof.with_name('ami-dev-ihm-wave-recovery-'+pilot+'.json') if pilot else proof
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(dict(source_flac_directory=str(source.resolve()),recordings=observations),indent=2)+'\n')
    temp.replace(dest)
    print(len(observations),sum(r['bytes'] for r in observations.values()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--pilot')
    args=p.parse_args()
    main(args.source,args.pilot)
