"""Compare AMI waveforms directly with Edinburgh's distribution, keeping per-recording receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryFile
import time

import requests
import soundfile as sf


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()


def digest_pcm(path, frames):
    h = hashlib.sha256()
    with sf.SoundFile(path) as audio:
        assert (audio.samplerate,audio.channels,audio.subtype,len(audio)) == (16000,1,'PCM_16',frames)
        for block in audio.blocks(blocksize=1<<17,dtype='int16'):
            h.update(block.astype('<i2',copy=False).tobytes())
    return h.hexdigest()


def download(url, wave):
    stalls = 0
    ranged = False
    cause = None
    while stalls<6:
        offset = wave.tell()
        headers = {'Accept-Encoding':'identity'}
        params = {}
        if ranged:
            block_size = 4<<20
            headers['Range'] = f'bytes={offset}-{offset+block_size-1}'
            params.update(offset=str(offset),bytes=str(block_size))
        try:
            with requests.get(url,headers=headers,params=params,stream=True,timeout=(15,60)) as response:
                response.raise_for_status()
                if response.status_code==206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers['Content-Range'])
                    assert match and int(match[1])==offset and int(match[1])<=int(match[2])<int(match[3])
                    total = int(match[3])
                elif response.status_code==200:
                    wave.seek(0)
                    wave.truncate()
                    total = int(response.headers['Content-Length']) if 'Content-Length' in response.headers else None
                else:
                    raise ValueError(f'Unexpected HTTP status {response.status_code}')
                for block in response.iter_content(1<<18):
                    wave.write(block)
                if total is None or wave.tell()==total:
                    return
        except requests.RequestException as err:
            cause = err
        ranged = True
        stalls = stalls+1 if wave.tell()<=offset else 0
        if stalls:
            time.sleep(stalls)
    raise IOError(f'Incomplete original WAV at {url}, received {wave.tell()} bytes') from cause


def verify(entry, split):
    source = root/'data'/('ami-dev' if split=='dev' else 'ami')/entry['file']
    with source.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['sha256']
    local_pcm = digest_pcm(source,entry['frames'])
    uri,channel = entry['session'],entry['channel']
    origin='https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus'
    urls=[f'{origin}/{uri}/audio/{source.name}']
    if channel=='ihm':
        urls.insert(0,f'{origin}/HeadsetAudio/{source.name}')
    directory = root/'staging/ami-provider'/split/channel
    directory.mkdir(exist_ok=True,parents=True)
    receipt = directory/(uri+'.json')
    with receipt.with_suffix('.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            assert row['url'] in urls and row['frames']==entry['frames'] and row['local_wav_sha256']==entry['sha256']
            assert row['official_pcm_sha256']==row['local_pcm_sha256']==local_pcm and row['match']
            return row
        for index,url in enumerate(urls):
            with TemporaryFile() as wave:
                try:
                    download(url,wave)
                except OSError:
                    if index+1==len(urls):
                        raise
                    continue
                length = wave.tell()
                wave.seek(0)
                digest = hashlib.file_digest(wave,'sha256').hexdigest()
                wave.seek(0)
                remote = digest_pcm(wave,entry['frames'])
                break
        row = dict(session=uri,split=split,channel=channel,url=url,frames=entry['frames'],official_bytes=length,
                   official_wav_sha256=digest,local_wav_sha256=entry['sha256'],official_pcm_sha256=remote,
                   local_pcm_sha256=local_pcm,match=remote==local_pcm)
        temporary = receipt.with_suffix('.pending')
        temporary.write_text(json.dumps(row,indent=2)+'\n')
        temporary.replace(receipt)
        print(split,uri,channel,row['match'],flush=True)
        assert row['match']
        return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=('test','dev','both'),default='test')
    parser.add_argument('--channel',choices=('all','ihm','sdm'),default='all')
    parser.add_argument('--session',help='Check one meeting and retain its receipt for the full verification.')
    args = parser.parse_args()
    jobs = []
    for split in (('test','dev') if args.split=='both' else (args.split,)):
        data = root/'data'/('ami-dev' if split=='dev' else 'ami')
        rows = json.loads((data/'manifest.json').read_bytes())
        selected = [row for row in rows if args.channel in ('all',row['channel'])]
        if args.channel=='ihm':
            assert len(selected)==len({r['session'] for r in selected})=={'test':16,'dev':18}[split]
        jobs.extend((row,split) for row in selected if args.session in (None,row['session']))
    assert jobs and len(jobs)==len({(r['session'],r['channel'],s) for r,s in jobs})
    name = 'ami-provider' if (args.split,args.channel)==('test','all') else f'ami-{args.split}-{args.channel}-edinburgh'
    if args.session:
        name+='-'+args.session
    completed={}
    errors=[]
    with ThreadPoolExecutor(2) as pool:
        futures={pool.submit(verify,row,split):(split,row['session'],row['channel']) for row,split in jobs}
        for future in as_completed(futures):
            key=futures[future]
            try:
                completed[key]=future.result()
            except (OSError,RuntimeError,requests.RequestException,ValueError,AssertionError) as err:
                cause=err.__cause__ or err
                response=getattr(cause,'response',None)
                errors.append(dict(split=key[0],session=key[1],channel=key[2],error=type(err).__name__,
                                   detail=str(err),http_status=response.status_code if response is not None else None))
                print('Unverified',key,str(cause),flush=True)
    results = [completed[(s,r['session'],r['channel'])] for r,s in jobs if (s,r['session'],r['channel']) in completed]
    dest = base/'evidence/inputs'/(name+('-coverage' if errors else '')+'.json')
    temporary = dest.with_suffix('.pending')
    payload=dict(requested=len(jobs),verified=results,unverified=sorted(errors,key=lambda row:(row['split'],row['session'],row['channel']))) if errors else results
    temporary.write_text(json.dumps(payload,indent=2)+'\n')
    temporary.replace(dest)
    if errors:
        raise SystemExit(f'{len(results)}/{len(jobs)} verified. See {dest}.')
    print(len(results),'original WAVs verified',flush=True)


if __name__=='__main__':
    main()
