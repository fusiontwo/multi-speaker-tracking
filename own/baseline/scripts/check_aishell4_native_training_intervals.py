"""Cross-check every official training TextGrid against the released RTTMs, waveform clocks and crop support."""
import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

import soundfile as sf
import torch

from baselines.beyond_der.data import targets
from evaluation.io import digest, read_jsonl


def parse_grid(data):
    for encoding in ('utf-8-sig','utf-16','gb18030'):
        try:
            src = data.decode(encoding)
            break
        except UnicodeError:
            continue
    else:
        raise ValueError('Invalid TextGrid encoding')
    header, *tiers = re.split(r'\s+item \[\d+\]:',src)
    if len(tiers)!=int(re.search(r'\bsize\s*=\s*(\d+)',header)[1]):
        raise ValueError('Missing Praat tiers')
    spans=[]
    for tier in tiers:
        metadata,*intervals=re.split(r'\s+intervals \[\d+\]:',tier)
        speaker=re.search(r'name\s*=\s*"([^"]+)"',metadata)[1]
        if len(intervals)!=int(re.search(r'intervals:\s*size\s*=\s*(\d+)',metadata)[1]):
            raise ValueError('Incomplete Praat interval roster')
        for cell in intervals:
            match=re.fullmatch(r'\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*"(.*)"\s*',cell,re.DOTALL)
            if not match:
                raise ValueError('Unparsed Praat interval')
            text=match[3].strip()
            if text:
                spans.append((speaker,float(match[1]),float(match[2]),text))
    return float(re.search(r'xmax\s*=\s*([\d.]+)',header)[1]),spans,len(tiers)


def compare(part, data, row, root):
    duration,spans,tier_count=parse_grid(data)
    path=Path(row['recordings'][0]['audio_paths'][0])
    assert path.parent.resolve()==(root/part).resolve() and row['split']=='train' and row['dataset']=='aishell4'
    src=path.with_suffix('.rttm')
    source_sha=digest(src)
    native={}
    for line in src.read_text().splitlines():
        t=line.split()
        assert t[1]==row['session']
        native.setdefault(t[7],[]).append((float(t[3]),float(t[3])+float(t[4])))
    reference=sorted((s,a,b) for s,rows in native.items() for a,b in rows)
    if reference!=sorted((s['speaker'],s['start'],s['end']) for s in row['utterances']):
        raise ValueError(f'Registered training labels differ from native RTTM in {row["session"]}')
    by_speaker={s:sorted(t) for s,t in native.items()}
    starts={s:[a for a,b in t] for s,t in by_speaker.items()}
    matched=set()
    only=Counter()
    residual=0.
    for speaker,a,b,text in spans:
        times=by_speaker.get(speaker,[])
        ix=bisect_left(starts.get(speaker,[]),a-0.000101)
        if ix<len(times) and max(abs(times[ix][0]-a),abs(times[ix][1]-b))<=0.000101 and (speaker,ix) not in matched:
            matched.add((speaker,ix))
            residual=max(residual,abs(a-times[ix][0]),abs(b-times[ix][1]))
        else:
            category=text if text=='.' or re.fullmatch(r'(<[^>]{1,8}>)+',text) else 'other text'
            only[category]+=1
    rate=sf.info(path)
    if rate.samplerate!=16000 or rate.channels!=1:
        raise ValueError('Unexpected registered microphone mean')
    width=60000
    frames=(rate.frames+80)//160
    y,_=targets(row['utterances'],frames)
    active=y.any(1).long()
    if frames<=width:
        possible=1
        empty=int(not active.any())
    else:
        prefix=torch.cat((active.new_zeros(1),active.cumsum(0)))
        possible=frames-width+1
        empty=int((prefix[width:]==prefix[:-width]).sum())
    return dict(textgrid_sha256=hashlib.sha256(data).hexdigest(),rttm_sha256=source_sha,tiers=tier_count,
                waveform_frames=rate.frames,grid_duration=duration,clock_difference_seconds=rate.duration-duration,
                rttm_intervals=len(reference),matched_rttm=len(matched),unmatched_rttm=len(reference)-len(matched),
                textgrid_only=only,max_matched_boundary_difference_seconds=residual,
                trailing_seconds_without_rttm=rate.duration-max(b for _,_,b in reference),
                native_uniform_crop_positions=possible,unlabeled_native_crop_positions=empty)


def check(root,manifest,roster):
    from scripts.acquire_aishell4_training import archive_stream

    rows={r['session']:r for r in read_jsonl(manifest)}
    source=json.loads(roster.read_text())
    recordings={}
    for part,origin in sorted(source['partitions'].items()):
        with archive_stream(origin['url'],part,True) as reader,gzip.GzipFile(fileobj=reader) as gz,tarfile.open(fileobj=gz,mode='r|') as archive:
            for member in archive:
                path=Path(member.name)
                if member.isfile() and path.parent==Path(part,'wav'):
                    break
                if not member.isfile() or path.parent!=Path(part,'TextGrid') or path.suffix!='.TextGrid':
                    continue
                sid=path.stem
                if sid in recordings or sid not in rows:
                    raise ValueError('Repeated or unexpected training recording')
                recording=compare(part,archive.extractfile(member).read(),rows[sid],root)
                if recording['rttm_sha256']!=source['by_recording'][sid]['reference']['sha256']:
                    raise ValueError('Different native RTTM')
                recordings[sid]=recording
        if reader.length!=origin['processed_bytes'] or reader.sha.hexdigest()!=origin['processed_sha256']:
            raise ValueError(f'Original archive prefix differs in {part}')
    if set(recordings)!=set(rows) or len(rows)!=191:
        raise ValueError('Incomplete training roster')
    return dict(recordings=recordings,source_roster_sha256=digest(roster),manifest_sha256=digest(manifest),
                training_recordings=len(rows),native_rttm_intervals=sum(x['rttm_intervals'] for x in recordings.values()),
                matched_intervals=sum(x['matched_rttm'] for x in recordings.values()),
                grid_only_labels=sum((Counter(x['textgrid_only']) for x in recordings.values()),Counter()),
                recordings_with_empty_native_crops=[s for s,r in recordings.items() if r['unlabeled_native_crop_positions']],
                max_audio_grid_duration_difference=max(abs(v['clock_difference_seconds']) for v in recordings.values()),
                scope='All training recordings, before chunk shuffling. Blank regions denote absence of released speaker labels.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','manifest','roster','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    result=check(args.root,args.manifest,args.roster)
    with args.out.open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    print({k:v for k,v in result.items() if k!='recordings'})
