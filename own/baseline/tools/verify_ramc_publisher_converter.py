"""Execute the pinned publisher's RTTM converter and compare the complete test reference by recording."""
import builtins
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import tarfile
from unittest.mock import patch
import zlib

import requests

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
dest = root/'outputs/ramc-publisher-converter'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def request(url, size=None):
    headers={'Accept-Encoding':'identity'}
    if size:
        headers['Range']=f'bytes=0-{size-1}'
    response=requests.get(url,headers=headers,timeout=(15,90))
    response.raise_for_status()
    if size:
        assert response.status_code==206 and response.headers['Content-Range'].startswith(f'bytes 0-{size-1}/')
        assert len(response.content)==size
    return response.content


def main():
    dest.mkdir(exist_ok=True)
    split = json.loads((base/'locks/ramc-split.json').read_bytes())
    mirror = json.loads((base/'locks/ramc-audio.json').read_bytes())
    corpus = root/'data/diarization-benchmarks/ramc'
    origin = json.loads((corpus/'origin.json').read_bytes())
    rows = {r['uid']:r for r in json.loads((corpus/'manifest.json').read_bytes())}
    git_url=f"https://raw.githubusercontent.com/{split['repo']}/{split['commit']}/"
    rosters={}
    for part in ('test','train','dev'):
        raw=request(git_url+f'tsv/{part}.tsv')
        rosters[part]=raw.decode().splitlines()
        (dest/(part+'.tsv')).write_bytes(raw)
    assert rosters['test']==split['ids'] and sha((dest/'test.tsv').read_bytes())==split['sha256']
    names=[f for group in rosters.values() for f in group]
    assert len(names)==len(set(names))==351
    txt = dest/'txt'
    txt.mkdir(exist_ok=True)
    prefixes={}
    for part,limit in [('dev',512<<10),('train',8<<20)]:
        url=f"https://huggingface.co/datasets/{mirror['id']}/resolve/{mirror['sha']}/{part}.tar.gz"
        compressed=request(url,limit)
        expected={Path(n).with_suffix('.txt').name for n in rosters[part]}
        extracted=set()
        with tarfile.open(fileobj=io.BytesIO(compressed),mode='r|gz') as stream:
            for m in stream:
                p=Path(m.name)
                if p.suffix=='.wav':
                    break
                if not m.isfile() or p.suffix!='.txt':
                    continue
                assert p.name in expected and p.name not in extracted
                (txt/p.name).write_bytes(stream.extractfile(m).read())
                extracted.add(p.name)
        assert extracted==expected
        prefixes[part]=dict(url=url,compressed_prefix_bytes=limit,sha256=sha(compressed),files=len(extracted))
    for uid,r in rows.items():
        name=uid+'.txt'
        raw=(root/'data/ramc/transcripts'/name).read_bytes()
        assert sha(raw)==r['original_txt_sha256']==origin['files'][name]
        (txt/name).write_bytes(raw)
    assert {p.stem for p in txt.glob('*.txt')}=={Path(n).stem for n in names}

    script=dest/'prepare_magicdata_180h.py'
    script.write_bytes(request(git_url+'sd/scripts/prepare_magicdata_180h.py'))
    tdir='/home/chenyifan/Datasets_3/MDT2021S003/TXT'
    wdir='/home/chenyifan/Datasets_3/MDT2021S003/WAV'
    old_list=os.listdir
    old_open=builtins.open
    def listed(path):
        if path==tdir:
            return old_list(txt)
        if path==wdir:
            return names.copy()
        return old_list(path)
    def opened(file,*args,**kwargs):
        if isinstance(file,str) and file.startswith(tdir+'/'):
            file=txt/Path(file).name
        return old_open(file,*args,**kwargs)
    save=os.getcwd()
    try:
        os.chdir(dest)
        with patch.object(os,'listdir',listed),patch.object(builtins,'open',opened):
            runpy.run_path(str(script),run_name='__main__')
    finally:
        os.chdir(save)
    split_checks={}
    for part,expected in rosters.items():
        scp=(dest/('wav.scp_'+part)).read_text().splitlines()
        ids=[line.split()[0]+'.wav' for line in scp]
        assert ids==expected
        split_checks[part]=dict(count=len(ids),roster_sha256=sha((dest/(part+'.tsv')).read_bytes()),
                                wav_scp_sha256=sha((dest/('wav.scp_'+part)).read_bytes()))
    by_file=defaultdict(list)
    for segment in (dest/'rttm_gt_test').read_bytes().splitlines(keepends=True):
        by_file[segment.split()[1].decode()].append(segment)
    assert set(by_file)==set(rows)
    ref={}
    counts=Counter()
    for uid,segments in by_file.items():
        data=b''.join(segments)
        assert data==Path(rows[uid]['ref']).read_bytes() and sha(data)==rows[uid]['reference_sha256']
        ref[uid]=dict(segments=len(segments),sha256=sha(data))
        counts.update(s.split()[7].decode() for s in segments)
    archive_prefix=request(origin['url'],65536)
    unpacked=zlib.decompressobj(31).decompress(archive_prefix,max_length=250000)
    with tarfile.open(fileobj=io.BytesIO(unpacked)) as archive:
        info=next(m for m in archive if m.name.endswith('/SPKINFO.txt'))
        speaker_bytes=archive.extractfile(info).read()
    speakers=list(csv.DictReader(io.StringIO(speaker_bytes.decode()),delimiter='\t'))
    known={r['SPEAKER_ID'] for r in speakers}
    placeholder='G00000000'
    assert (set(counts)-known)=={placeholder}
    rttm=b''.join(b''.join(by_file[k]) for k in sorted(by_file))
    assert rttm==(corpus/'rttm').read_bytes()
    out=dict(publisher_script_url=git_url+'sd/scripts/prepare_magicdata_180h.py',source_sha256=sha(script.read_bytes()),
             split_checks=split_checks,archive_prefixes_for_development_and_training_transcripts=prefixes,
             wav_directory_source='Combined official WAV filename lists. The converter lists the directory and reads only TXT files.',
             test_wav_and_transcript_origin_sha256=sha((corpus/'origin.json').read_bytes()),
             spkinfo_sha256=sha(speaker_bytes),spkinfo_archive_prefix_sha256=sha(archive_prefix),
             catalog_speakers=len(known),catalog_test_speaker_ids=len(set(counts)&known),
             test_placeholder_segments=counts[placeholder],total_test_segments=sum(counts.values()),
             equal_test_reference_files=len(ref),sorted_test_rttm_sha256=sha(rttm),
             native_test_rttm_sha256=sha((dest/'rttm_gt_test').read_bytes()),test_recordings=ref)
    (base/'evidence/inputs/ramc-native-publisher-reference.json').write_text(json.dumps(out,indent=2)+'\n')
    print(len(ref),len(known),out['catalog_test_speaker_ids'],counts[placeholder],out['total_test_segments'])


if __name__=='__main__':
    main()
