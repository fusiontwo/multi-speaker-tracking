"""Replay both training crop schedules and verify the original Praat/RTTM alignment."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.request import Request, urlopen

import soundfile as sf
import torch

from baselines.beyond_der.data import chunk_shuffle, load_example, targets, training_crop
from baselines.beyond_der.train import select_recording
from evaluation.io import digest, read_jsonl


def read_native_grid(part, sid, source):
    name = f'{part}/TextGrid/{sid}.TextGrid'
    request = Request(source['url'], headers={'Range': 'bytes=0-33554431', 'Accept-Encoding': 'identity'})
    with urlopen(request, timeout=90) as raw, gzip.GzipFile(fileobj=raw) as gz:
        if raw.status != 206 or raw.headers['Content-Range'] != f"bytes 0-33554431/{source['archive_bytes']}":
            raise ValueError('Unexpected original archive prefix')
        with tarfile.open(fileobj=gz, mode='r|') as tar:
            for member in tar:
                if member.name.lstrip('./') == name and member.isfile():
                    data = tar.extractfile(member).read()
                    break
            else:
                raise ValueError(f'Missing original archive member {name}')
    s = data.decode('utf-8-sig')
    tiers = {}
    markers = []
    for tier in re.split(r'\s+item \[\d+\]:', s)[1:]:
        speaker = re.search(r'name = "([^"]+)"', tier)[1]
        intervals = re.findall(r'intervals \[\d+\]:\s*xmin = ([0-9.]+)\s*xmax = ([0-9.]+)\s*text = "(.*)"', tier)
        if len(intervals) != int(re.search(r'intervals: size = (\d+)', tier)[1]):
            raise ValueError('Unparsed original TextGrid intervals')
        # The native RTTM omits intervals whose entire Praat label is the <%> event.
        tiers[speaker] = [(float(a), float(b)) for a, b, text in intervals if text.strip() not in ('','<%>')]
        markers.extend(dict(speaker=speaker,start=float(a),end=float(b),text='<%>')
                       for a,b,text in intervals if text.strip()=='<%>')
    return data, tiers, markers, float(re.search(r'xmax\s*=\s*([0-9.]+)',s)[1])


def check(manifest, config, seed, expected, source):
    cfg = json.loads(config.read_text())['training']
    rows = [r for r in read_jsonl(manifest) if r['split']=='train']
    if len(rows)!=expected:
        raise ValueError('Wrong training roster')
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(rows), generator=rng).tolist()
    old, new, changed = Counter(), Counter(), []
    for position, index in enumerate(order):
        row = rows[index]
        recording = select_recording(row)
        wave = Path(recording['audio_paths'][0])
        info = sf.info(wave)
        [(begin,end)] = row['uem']
        assert info.samplerate==16000
        if begin==0 and end>=info.duration-1/16000:
            end = info.duration
        frames = (round(end*16000)-round(begin*16000)+80)//160
        labels, speakers = targets(row['utterances'],frames,begin)
        x, y = chunk_shuffle(torch.arange(frames),labels,rng,cfg['chunk_frames'],cfg['shuffle_probability'])
        length = round(cfg['crop_seconds']*100)
        control = torch.Generator().set_state(rng.get_state())
        offset = int(torch.randint(frames-length+1, (), generator=control)) if frames>length else 0
        xo, yo, drawn, start = training_crop(x,y,length,rng,row['session'])
        if drawn!=offset or not torch.equal(control.get_state(),rng.get_state()):
            raise ValueError('Primary random schedule changed')
        old_count, new_count = int(y[offset:offset+length].any(0).sum()), int(yo.any(0).sum())
        old[old_count] += 1
        new[new_count] += 1
        if start==offset:
            if not torch.equal(xo,x[offset:offset+length]) or not torch.equal(yo,y[offset:offset+length]):
                raise ValueError('Unaffected crop changed')
            continue
        if old_count or not new_count:
            raise ValueError('Invalid replacement')
        xf, yf, actual_speakers, _, _ = load_example(row,recording)
        if len(xf)!=frames or not torch.equal(yf,labels) or speakers!=actual_speakers:
            raise ValueError('Waveform frontend clock differs from label replay')
        part = wave.parent.name
        grid, tiers, markers, duration = read_native_grid(part, row['session'], source['partitions'][part])
        by_speaker = {speaker: sorted((u['start'],u['end']) for u in row['utterances'] if u['speaker']==speaker)
                      for speaker in speakers}
        if set(tiers)!=set(speakers) or abs(duration-info.duration)>1/16000:
            raise ValueError('Different native reference identity or clock')
        for s in speakers:
            for a,b in zip(tiers[s],by_speaker[s],strict=True):
                if max(abs(i-j) for i,j in zip(a,b,strict=True))>0.00011:
                    raise ValueError('Original TextGrid and RTTM disagree')
        changed.append(dict(session=row['session'],position_zero_based=position,old_start=offset,new_start=start,
                            frames=frames,training_crop_frames=len(xo),speakers_before=old_count,speakers_after=new_count,
                            duration=duration,last_annotated_end=max(b for spans in tiers.values() for _,b in spans),
                            active_frames=int(labels.any(1).sum()),wave_sha256=digest(wave),
                            original_rttm_sha256=digest(wave.with_suffix('.rttm')),textgrid_sha256=hashlib.sha256(grid).hexdigest(),
                            native_source=source['partitions'][part]['url'],native_tier_intervals=sum(map(len,tiers.values())),
                            textgrid_only_events=markers))
    return dict(manifest_sha256=digest(manifest),config_sha256=digest(config),seed=seed,recordings=len(rows),
                before_counts=old,after_counts=new,changed=changed,unchanged=len(rows)-len(changed),
                final_generator_sha256=hashlib.sha256(rng.get_state().numpy().tobytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','config','source_roster','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--expected',required=True,type=int)
    parser.add_argument('--seed',type=int,default=2026)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=check(args.manifest,args.config,args.seed,args.expected,json.loads(args.source_roster.read_text()))
    with args.output.open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    print(json.dumps(result),flush=True)
