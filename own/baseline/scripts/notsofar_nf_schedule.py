"""Generate an independently reconstructible near-field training schedule from original solo turns."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import gzip
import importlib.util
import json
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd

from evaluation.io import digest
from scripts.notsofar_close_talk_sources import ROOT as SOURCES
from scripts.serial_experiments import save

ROOT=Path('data_external/mca_near_field')
AUTHOR=Path('vendor/jsalt_simulation')
GEN=AUTHOR/'tools/gen_mixspec_mtg_gb.py'
DYNAMICS=AUTHOR/'configs/common/meeting_dynamics_chime8_8spk2_gb.json'
ROOM=AUTHOR/'configs/common/meeting_reverb_circular7_chime8.json'
RATE=16000
SEED=50


def catalog():
    p=SOURCES/'speaker_turns.csv.gz'
    if json.loads((SOURCES/'inventory.json').read_text())['turns_sha256']!=digest(p):raise ValueError('Native source map changed')
    train=pd.read_csv(p).query('split=="train"');rows=[]
    for meeting,g in train.groupby('meeting',sort=True):
        starts=g.start.to_numpy();ends=g.end.to_numpy();speakers=g.speaker.to_numpy()
        for item in g.itertuples():
            if ((speakers!=item.speaker)&(starts<item.end)&(item.start<ends)).any():continue
            a,b=int(item.start*RATE),int(item.end*RATE)
            if b<=a:continue
            uid=f'{meeting}_{item.speaker}_{a}_{b}'
            rows.append(dict(utterance_id=uid,speaker_id=item.speaker,meeting=meeting,file=item.file,sha256=item.lfs_sha256,
                start_sample=a,end_sample=b,number_of_samples=b-a,length_in_seconds=(b-a)/RATE))
    if len({r['utterance_id'] for r in rows})!=len(rows):raise ValueError('Duplicate physical turn')
    return rows


def schedule():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'rounds').mkdir(exist_ok=True)
    src=catalog()
    grouped=defaultdict(list)
    for r in src:
        grouped[r['speaker_id']].append({k:r[k] for k in ['utterance_id','speaker_id','number_of_samples','length_in_seconds']})
    rule=dict(base_seed=SEED,sample_rate=RATE,source_sha256=digest(SOURCES/'speaker_turns.csv.gz'),
              author_dynamics=digest(DYNAMICS),author_scheduler=digest(GEN),author_room=digest(ROOM),
              source_selection='Whole annotated train turns with no strict intersection with another annotated speaker. Use the organizer floor-to-sample convention and all eligible wearer files. Schedule repeats the source pool with independent seeds. Stop at the first complete native scene reaching 700 h.')
    native=importlib.util.spec_from_file_location('published_jsalt',GEN);module=importlib.util.module_from_spec(native);native.loader.exec_module(module)
    save(ROOT/'catalog.json',dict(protocol=rule,sources=src))
    return grouped,module,rule


def main():
    args=argparse.ArgumentParser();args.add_argument('--first',action='store_true');a=args.parse_args()
    grouped,module,rule=schedule()
    samples=count=0;receipts={};index=0
    target=700*3600*RATE
    while samples<target:
        f=ROOT/'rounds'/f'{index:04d}.json.gz';cp=f.with_suffix('.receipt.json')
        if not cp.is_file():
            random.seed(SEED+index);np.random.seed(SEED+index)
            with open(os.devnull,'w') as sink,redirect_stdout(sink):
                sessions=module.gen_session(grouped,'unused',json.loads(DYNAMICS.read_text()))
            rr=[];elapsed=0
            for session in sessions:
                inputs=[(v['utterance_id'],int(RATE*v['offset'])) for v in session['utterances']]
                total=max(t+v['number_of_samples'] for (_,t),v in zip(inputs,session['utterances'],strict=True))
                if total<=0 or min(t for _,t in inputs)<0:raise ValueError('Invalid native timestamp')
                rr.append(dict(samples=total,inputs=inputs));elapsed+=total
                if samples+elapsed>=target:break
            if not rr:raise ValueError('No native simulated meetings')
            tmp=f.with_suffix('.tmp')
            tmp.write_bytes(gzip.compress(json.dumps(rr,separators=(',',':')).encode(),compresslevel=5,mtime=0))
            tmp.replace(f)
            save(cp,dict(round=index,seed=SEED+index,rooms=len(rr),samples=elapsed,sha256=digest(f),protocol=rule))
        proof=json.loads(cp.read_text())
        if proof['protocol']!=rule or proof['sha256']!=digest(f):raise ValueError('Changed native schedule')
        receipts[str(cp.relative_to(ROOT))]=digest(cp);samples+=proof['samples'];count+=proof['rooms']
        if index==0:
            pilot=ROOT/'first_schedule.json'
            entry=dict(round_sha256=proof['sha256'],catalog_sha256=digest(ROOT/'catalog.json'),seed=SEED)
            if pilot.is_file() and json.loads(pilot.read_text())!=entry:raise ValueError('Changed first schedule')
            save(pilot,entry)
            if a.first:return
        index+=1
        if index%100==0:print(index,count,samples/(RATE*3600),'scheduled hours',flush=True)
    save(ROOT/'schedule.json',dict(rooms=count,rounds=index,scheduled_hours=samples/(RATE*3600),samples=samples,
        protocol=rule,round_receipts=receipts,catalog_sha256=digest(ROOT/'catalog.json'),
        scope='Deterministic source and offset schedules generated with the author team’s published CHiME mixing configuration. No simulated waveform is counted as rendered without its separate receipt. Exact NF-Sim manifests were not publicly identified.'))


if __name__=='__main__':
    main()
