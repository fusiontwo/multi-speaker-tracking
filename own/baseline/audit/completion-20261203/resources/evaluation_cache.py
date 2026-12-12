"""Relocate only the three public input rosters whose exact content is already pinned."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import wave
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import local_cache as cache

def records():
    data=cache.DATA
    live=Path(os.environ['XDG_RUNTIME_DIR'])/'speech-official-audio-cache'
    nsf=data.parent/'staging/raw-inputs/nsf-audio.json'
    hard={r['rfilename']:r['lfs']['sha256'] for r in cache.read(cache.ROOT/'locks/nsf-audio.json')['files'] if 'lfs' in r}
    waves={}
    for rel,r in cache.read(nsf).items():
        h=r['raw_sha256']
        assert hard[rel]==h and len(h)==64 and (data/'nsf-audio'/rel).samefile(live/h)
        waves[live/h]=(h,r['raw_bytes'])
    assert len(waves)==160
    groups={'nsf-raw':waves}
    for name,path,folder,n in [
        ('ramc',data/'diarization-benchmarks/ramc/manifest.json',data/'ramc/audio',43),
        ('nsf-mixed',data/'nemotron-eval/mhm.json',data/'nsf-close/mixed',80)]:
        src=folder.resolve(strict=True)
        rows=cache.read(path)
        current={}
        for row in rows:
            f=Path(row['file'])
            k=src/f.name
            assert f.samefile(k)
            entry=(row['sha256'],k.stat().st_size)
            assert k not in current or current[k]==entry
            current[k]=entry
        assert len(current)==n and set(src.glob('*.flac'))==set(current)
        groups[name]=current
    return groups

def maintain(stable_seconds=0):
    start=None
    while True:
        state=cache.guard['host']()
        if state['available']<36*2**30 or state['full_psi10']>=.1 or state['disk_free']<43_500_000_000:
            start=None
        else:
            now=time.monotonic()
            if start is None:
                start=now
            if now-start>=stable_seconds:
                return
        time.sleep(1)

def destinations(groups):
    result={}
    for name,items in groups.items():
        source=next(iter(items)).parent
        staged=cache.DATA.parent/'staging/shm-relocated'
        if source.is_relative_to('/dev/shm'):
            cold=staged/source.relative_to('/dev/shm')
            if cold.resolve()==cold and all((cold/p.name).is_file() and not (cold/p.name).is_symlink()
                    and (cold/p.name).stat().st_size==n for p,(_,n) in items.items()):
                result[name]=cold
                continue
        result[name]=cache.DEST/name
    return result

def verify_consumer_audio():
    result={}
    raw=cache.read(cache.DATA.parent/'staging/raw-inputs/nsf-audio.json')
    for name,entry in raw.items():
        path=cache.DATA/'nsf-audio'/name
        expected=bytes.fromhex(entry['wav_header'])
        with path.open('rb') as stream:
            assert stream.read(len(expected))==expected
        with wave.open(str(path),'rb') as audio:
            assert (audio.getnchannels(),audio.getframerate(),audio.getsampwidth())==(1,16000,2)
            assert 2*audio.getnframes()+len(expected)+len(bytes.fromhex(entry['wav_suffix']))==entry['raw_bytes']
    result['nsf-raw']=len(raw)
    for name,manifest in [('ramc','diarization-benchmarks/ramc/manifest.json'),('nsf-mixed','nemotron-eval/mhm.json')]:
        checked=set()
        for row in cache.read(cache.DATA/manifest):
            path=Path(row['file'])
            with path.open('rb') as stream:
                header=stream.read(42)
            assert header[:4]==b'fLaC' and header[4]&127==0 and int.from_bytes(header[5:8],'big')==34
            fields=int.from_bytes(header[18:26],'big')
            assert fields>>44==16000 and fields&((1<<36)-1)==row['frames']
            checked.add(path)
        result[name]=len(checked)
    assert result=={'nsf-raw':160,'ramc':43,'nsf-mixed':80}
    return result

def run():
    maintain(20)
    groups=records()
    outputs=destinations(groups)
    assert cache.DEST.resolve(strict=True)==cache.DEST
    protected=cache.read(cache.ROOT/'evidence/inputs/directive-protected-20261202.json')['sha256']
    excluded={(cache.ROOT/k).resolve() for k in protected}
    assert len(protected)==100 and all(cache.digest(cache.ROOT/k)==v for k,v in protected.items())
    before=cache.guard['host']()
    roots={next(iter(items)).parent for items in groups.values()}
    # Some datasets share one tmpfs. Count capacity once per filesystem.
    roots={p.stat().st_dev:p for p in roots}
    free_before={n:shutil.disk_usage(p).free for n,p in roots.items()}
    size=sum(n for name,items in groups.items() for p,(_,n) in items.items() if not (outputs[name]/p.name).is_file())
    assert before['disk_free']-size>43_500_000_000
    cache.wait_safe=maintain
    details={}
    for name,items in groups.items():
        out=outputs[name]
        out.mkdir(exist_ok=True)
        assert not out.is_symlink()
        for p,(h,n) in sorted(items.items()):
            dest=out/p.name
            assert p.resolve() not in excluded and dest not in excluded and p.stat().st_size==n
            cache.relocate(p,dest,h)
        details[name]=dict(files={p.name:[n,h] for p,(h,n) in items.items()},destination=str(out),
                           original=str(next(iter(items)).parent),bytes=sum(n for _,n in items.values()))
    assert records()==groups
    consumers=verify_consumer_audio()
    assert all(cache.digest(cache.ROOT/k)==v for k,v in protected.items())
    status=dict(at=time.time(),groups=details,initial=before,final=cache.guard['host'](),protected_matches=100,
                consumer_headers_verified=consumers,required_new_copy_bytes=size,
                delta_by_tmpfs={str(p):shutil.disk_usage(p).free-free_before[n] for n,p in roots.items()})
    path=HERE/'evaluation-cache.json'
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(status,indent=1)+'\n')
    tmp.replace(path)

if __name__=='__main__':
    if sys.argv[1:]==['inspect']:
        print({k:[len(v),sum(n for _,n in v.values())] for k,v in records().items()})
    elif sys.argv[1:]==['transfer']:
        with (HERE/'public-transfer.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            run()
    else:
        raise SystemExit('expected inspect or transfer')
