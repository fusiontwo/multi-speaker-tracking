"""Compare simultaneous-source definitions on the organizer's actual NAO activity annotations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/'.artifacts/data/locata'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def header(path):
    with path.open('rb') as f:
        riff,_,wave=struct.unpack('<4sI4s',f.read(12))
        assert (riff,wave)==(b'RIFF',b'WAVE')
        while True:
            kind,n=struct.unpack('<4sI',f.read(8))
            if kind==b'fmt ':
                fmt,ch,sr,bps,step,bits=struct.unpack('<HHIIHH',f.read(16))
                assert ch==12 and bps==sr*step and bits*ch==8*step
                f.seek(n-16,1)
            elif kind==b'data':
                assert n%step==0
                return sr,n//step
            else:
                f.seek(n,1)
            f.seek(n%2,1)


def inspect(tracks,sr):
    n=len(tracks[0])
    assert all(len(r)==n and np.all((r==0)|(r==1)) for r in tracks)
    simultaneous=np.sum(tracks,axis=0,dtype='u1')
    hist=np.bincount(simultaneous,minlength=len(tracks)+1)
    # Independently integrate each binary track's transitions at native sample resolution.
    changes=Counter()
    for track in tracks:
        indices=np.flatnonzero(track[1:]!=track[:-1])+1
        changes[0]+=int(track[0])
        changes[n]-=int(track[-1])
        for i in indices:
            changes[int(i)]+=1 if track[i] else -1
    intervals=Counter()
    active=0
    prev=0
    for i,change in sorted(changes.items()):
        intervals[active]+=i-prev
        active+=change
        prev=i
    assert prev==n and active==0 and hist.tolist()==[intervals[i] for i in range(len(hist))]
    assert sum(hist)==n and sr%4==0
    width=sr//4
    grid=simultaneous[:n//width*width].reshape(-1,width)
    return dict(samples=n,frame_samples=width,complete_250ms=len(grid),peak=int(simultaneous.max()),
                samples_by_simultaneous_count=hist.tolist(),whole_frames_by_constant_count=[int(np.sum((grid==i).all(axis=1))) for i in range(len(hist))])


def main():
    path=HERE/'release-protocol.json'
    catalog=json.loads(path.read_bytes())
    listed=catalog['task2_source_inventory_check']['details']
    positive=inspect([np.array([1,1,1,0,0,0,1,0]),np.array([1,1,1,0,1,0,1,0]),np.array([0,0,1,0,0,0,0,0])],8)
    assert positive['samples_by_simultaneous_count']==[3,1,3,1] and positive['whole_frames_by_constant_count']==[0,0,1,0]
    rows={}
    for key,targets in sorted(listed.items()):
        root=DATA/key/'benchmark2'
        sr,samples=header(root/'audio_array_benchmark2.wav')
        tracks=[]
        shas={}
        for name,meta in sorted(targets.items()):
            p=root/f'VAD_benchmark2_{name}.txt'
            raw=p.read_bytes()
            shas[name]=digest(raw)
            assert shas[name]==catalog['inventory']['task2'][key][p.name]==meta['sha256']
            title,body=raw.split(b'\n',1)
            assert title.strip()==b'VAD'
            data=body.translate(None,b'\r\n')
            track=np.frombuffer(data,dtype='u1')-ord('0')
            assert len(track)==meta['total'] and int(track.sum())==meta['active']
            tracks.append(track)
        row=inspect(tracks,sr)
        assert row['samples']==samples
        rows[key]=dict(**row,rate=sr,source_sha256=shas)
    selections=dict(any_exactly_two=[k for k,r in rows.items() if r['samples_by_simultaneous_count'][2]],
                    whole_frame_exactly_two=[k for k,r in rows.items() if r['whole_frames_by_constant_count'][2]],
                    peak_exactly_two=[k for k,r in rows.items() if r['peak']==2],
                    whole_frame_exactly_one=[k for k,r in rows.items() if r['whole_frames_by_constant_count'][1]])
    assert len(rows)==15
    out=dict(rows=rows,selections=selections,source_inventory_sha256=digest(json.dumps(listed,sort_keys=True).encode()),
             registration_sha256=digest((HERE/'locata-roster-registration.md').read_bytes()),
             verifier_sha256=digest(Path(__file__).read_bytes()),paper=catalog['paper'],organizer=catalog['locata_organizer'],
             official_author_roster=False)
    p=HERE/'locata-simultaneous.json'
    new=p.with_suffix('.pending')
    new.write_text(json.dumps(out,indent=1)+'\n')
    new.replace(p)
    print({k:len(v) for k,v in selections.items()})

if __name__=='__main__':
    main()
