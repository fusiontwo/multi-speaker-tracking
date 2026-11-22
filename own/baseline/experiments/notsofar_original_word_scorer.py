"""Cross-check timed raw ASR against original NOTSOFAR turn references and scorer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl
from experiments.notsofar_word_attribution import assign_words
sys.path.insert(0,str(Path('vendor/notsofar_challenge').resolve()))
from utils.scoring import calc_wer

M=Path('results/metrics')
BASE=M/'notsofar_timed_asr'
OUT=M/'notsofar_organizer_asr'
PROFILES=['single_stream','baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline','reference_activity']


def grade(folder,s,assigned):
    dst=OUT/s['split']/s['session']
    dst.mkdir(parents=True,exist_ok=True)
    done=dst/'scores.json'
    if done.exists():
        r=json.loads(done.read_text())
        if r['source_sha256']!=digest(__file__) or r['aligned_sha256']!=digest(folder/'ctm.jsonl'):raise ValueError('Registered organizer scoring changed')
        return
    original=Path(s['utterances'][0]['annotation_source'])
    frame=pd.DataFrame(json.loads(original.read_text()))
    frame['meeting_id']=s['session']
    sid=s['session']+'_'+json.loads((folder/'complete.json').read_text())['device']
    words=[dict(session_id=sid,words=z['word'],start_time=z['start'],end_time=z['end'],speaker='stream0') for z in read_jsonl(folder/'ctm.jsonl')]
    rows=[]
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        temp=Path(tmp);orc=temp/'stream.json';orc.write_text(json.dumps(words))
        for name,segments in assigned.items():
            hyp=words if name=='single_stream' else assign_words(words,segments)
            hp=temp/(name+'.json');hp.write_text(json.dumps(hyp))
            result=calc_wer(str(temp/name),str(hp),str(orc),frame,tn='chime8',collar=5,save_visualizations=False)
            if len(result)!=1:raise ValueError('Expected one official organizer session')
            x=result.iloc[0]
            ref=temp/name/'ref.json';h=digest(ref);ref48=dst/'normalized_reference.json'
            if ref48.exists() and digest(ref48)!=h:raise ValueError('Reference normalized differently across methods')
            if not ref48.exists():ref.replace(ref48)
            rows.append(dict(profile=name,tc_errors=int(x.tcp_errors),tc_words=int(x.tcp_length),
                sub=int(x.tcp_substitutions),ins=int(x.tcp_insertions),delete=int(x.tcp_deletions),tcpWER=float(x.tcp_wer),
                assignment=x.tcp_assignment,orc_errors=int(x.tcorc_errors),orc_words=int(x.tcorc_length),tcorcWER=float(x.tcorc_wer),
                hypothesis_sha256=digest(hp),single_physical_stream_sha256=digest(orc)))
    if len({v['orc_errors'] for v in rows})!=1 or len({v['tc_words'] for v in rows})!=1:raise ValueError('Separate speaker profiles changed the baseline or reference')
    got=dict(session=s['session'],device=sid,conditions=rows,ref_sha256=digest(original),normalized_ref_sha256=digest(ref48),
        aligned_sha256=digest(folder/'ctm.jsonl'),source_sha256=digest(__file__),
        official_code_sha256=digest('vendor/notsofar_challenge/utils/scoring.py'))
    p=done.with_suffix('.tmp');p.write_text(json.dumps(got,indent=2)+'\n');p.replace(done)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],default='test');ap.add_argument('--watch',action='store_true')
    args=ap.parse_args();base=BASE/args.split
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==args.split}
    ids=json.loads((base/'protocol.json').read_text())['devices']
    names=PROFILES if args.split=='test' else ['single_stream','reference_activity']
    frozen={n:{r['session']:r for r in read_jsonl(M/'beyond_der_local'/n/'notsofar/predictions.jsonl')} for n in names if n not in ('single_stream','reference_activity')}
    dest=OUT/args.split
    while True:
        for sid,device in sorted(ids.items()):
            folder=base/sid
            if not (folder/'complete.json').exists():continue
            s=sessions[sid]
            choices={n:(s['utterances'] if n=='reference_activity' else [] if n=='single_stream' else frozen[n][sid]['segments']) for n in names}
            if any(frozen[n][sid]['recording']!=device for n in frozen):raise ValueError('Mismatched target device')
            grade(folder,s,choices)
        if all((dest/sid/'scores.json').exists() for sid in ids):break
        if not args.watch:raise ValueError('Expected more timed hypotheses')
        time.sleep(35)
    data=[];checks={}
    for sid in ids:
        p=dest/sid/'scores.json';v=json.loads(p.read_text());checks[sid]=digest(p)
        data.extend(dict(session=sid,**c) for c in v['conditions'])
    frame=pd.DataFrame(data);frame.to_csv(dest/'meeting_scores.csv',index=False)
    out=[]
    for profile,g in frame.groupby('profile'):
        for label,errors,words in [('tcpWER','tc_errors','tc_words'),('tcorcWER','orc_errors','orc_words')]:
            a=g[[errors,words]].to_numpy();boots=a[np.random.default_rng(2026).integers(0,len(a),(2000,len(a)))].sum(1)
            out.append(dict(profile=profile,metric=label,meetings=len(a),errors=int(a[:,0].sum()),words=int(a[:,1].sum()),
                rate=a[:,0].sum()/a[:,1].sum(),meeting_CI95=np.quantile(boots[:,0]/boots[:,1],[.025,.975]).tolist()))
    (dest/'summary.json').write_text(json.dumps(dict(meetings=len(ids),conditions=out,receipts=checks,source_sha256=digest(__file__),
        table_sha256=digest(dest/'meeting_scores.csv'),scope='Unmodified organizer calc_wer with original GT turn text and times, CHiME8 normalization, five-second collar, and the same one-microphone decoder outputs. One physical stream for tcorcWER. Local cross-corpus recognizer and diarizers, one device per meeting.'),indent=2)+'\n')


if __name__=='__main__':main()
