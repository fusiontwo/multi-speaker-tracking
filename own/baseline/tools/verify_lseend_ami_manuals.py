"""Verify AMI annotation archive revisions and reconstruct the evaluation speech intervals from NXT."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import urllib.request
from xml.etree import ElementTree as ET
import zipfile

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'
docs=root/'docs'
lock_path=base/'locks/ami-manual-archives.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def acquire(item):
    path=docs/item['file']
    if not path.is_file():
        request=urllib.request.Request(item['url'],headers={'Range':f"bytes=0-{item['bytes']-1}"})
        with urllib.request.urlopen(request,timeout=45) as response, tempfile.NamedTemporaryFile(dir=docs,delete=False) as tmp:
            try:
                while block:=response.read(262144):
                    tmp.write(block)
                tmp.flush()
                candidate=Path(tmp.name)
                assert candidate.stat().st_size==item['bytes'] and sha(candidate)==item['sha256']
                candidate.replace(path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256']
    return path


def zip_members(archive):
    members={i.filename:digest(archive.read(i)) for i in archive.infolist() if not i.is_dir()}
    assert len(members)==sum(not i.is_dir() for i in archive.infolist())
    return members


def word_intervals(raw):
    spans=[]
    n=0
    for el in ET.fromstring(raw):
        if el.tag!='w' or el.get('punc')=='true' or el.get('starttime') is None or el.get('endtime') is None:
            continue
        a,b=map(Decimal,(el.get('starttime'),el.get('endtime')))
        if a.is_finite() and b.is_finite() and a<b:
            spans.append((a,b))
            n+=1
    merged=[]
    for a,b in sorted(spans):
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:
            merged.append((a,b))
    return n,merged


def register(archive, hashes, meetings, split, uid):
    rttm=root/'src/ami/only_words/rttms'/split/(uid+'.rttm')
    registered=json.loads((inputs/'lseend-annotation-sets.json').read_bytes())['splits'][split]['variants']['only_words']['rttm_sha256'][uid]
    assert sha(rttm)==registered
    ref=defaultdict(set)
    for row in rttm.read_text().splitlines():
        f=row.split(); assert f[0]=='SPEAKER' and f[1]==uid
        a,d=map(Decimal,f[3:5]);ref[f[7]].add((a,a+d))
    speakers={}
    for person in meetings[uid]:
        if 'nxt_agent' not in person.attrib:
            continue
        tag=person.attrib['nxt_agent']
        speaker=person.attrib['global_name']
        fname='words/'+uid+'.'+tag+'.words.xml'
        data=archive.read(fname)
        assert digest(data)==hashes[fname]
        words,segments=word_intervals(data)
        r=set(segments); s=ref.get(speaker,set())
        assert speaker not in speakers
        speakers[speaker]=dict(file=fname,xml_sha256=hashes[fname],positive_duration_words=words,
                               generated_intervals=len(r),registered_intervals=len(s),only_in_xml=len(r-s),only_in_rttm=len(s-r),
                               example_only_in_xml=[[str(a),str(b)] for a,b in sorted(r-s)[:3]],
                               example_only_in_rttm=[[str(a),str(b)] for a,b in sorted(s-r)[:3]])
    assert set(ref)<=set(speakers)
    return dict(split=split,rttm_sha256=registered,speakers=speakers)


def verify(pilot):
    lock=json.loads(lock_path.read_bytes())
    paths=[acquire(row) for row in lock.values()]
    with zipfile.ZipFile(paths[0]) as old, zipfile.ZipFile(paths[1]) as latest:
        release=zip_members(latest)
        earlier=zip_members(old)
        with tarfile.open(paths[2],mode='r|gz') as tar:
            mirrored={}
            for member in tar:
                if member.isfile():
                    assert member.name not in mirrored
                    mirrored[member.name]=hashlib.file_digest(tar.extractfile(member),'sha256').hexdigest()
        assert release.keys()==earlier.keys()
        changed=sorted(k for k in release if release[k]!=earlier[k])
        mirrored_changed=sorted(k for k in mirrored.keys()&earlier.keys() if mirrored[k]!=earlier[k])
        combined=digest(json.dumps(earlier,sort_keys=True,separators=(',',':')).encode())
        meta='corpusResources/meetings.xml'
        meetings={e.attrib['observation']:e for e in ET.fromstring(latest.read(meta)) if 'observation' in e.attrib}
        out={}
        for split in ('dev','test'):
            roster=sorted((root/'src/ami/lists'/(split+'.meetings.txt')).read_text().split())
            assert len(roster)==(18 if split=='dev' else 16)
            for uid in roster:
                if pilot and uid!='IS1008c':
                    continue
                out[uid]=register(latest,release,meetings,split,uid)
        for uid,rec in out.items():
            for speaker in rec['speakers'].values():
                f=speaker['file']
                assert release[f]==earlier[f]==mirrored[f]
        assert release[meta]==earlier[meta]==mirrored[meta]
        totals=Counter()
        for row in out.values():
            totals.update(meetings=1,speaker_tracks=len(row['speakers']))
            for s in row['speakers'].values():
                totals.update({k:s[k] for k in ('positive_duration_words','registered_intervals','generated_intervals','only_in_xml','only_in_rttm')})
        report=dict(archives=lock,member_sha256_map_edinburgh_161=combined,edinburgh_files=len(earlier),
                    changed_members_161_to_162=changed,mirror_files=len(mirrored),
                    mirror_only=sorted(mirrored.keys()-earlier.keys()),edinburgh_only=sorted(earlier.keys()-mirrored.keys()),
                    different_common_members_mirror=mirrored_changed,
                    meeting_metadata_sha256=release[meta],totals=dict(totals),rows=out,
                    scope='Word-only positive-duration time intervals unioned separately per named speaker, using the AMI corpus own XML and speaker identities. This verifies references, not the LS-EEND authors 8 kHz waveforms.')
    target=inputs/('lseend-ami-manual-'+('pilot' if pilot else 'full')+'.json')
    if target.exists():
        assert json.loads(target.read_bytes())==report
    else:
        tmp=target.with_suffix('.pending');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(target)
    print(changed,mirrored_changed[:6],dict(totals))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    verify(parser.parse_args().pilot)
