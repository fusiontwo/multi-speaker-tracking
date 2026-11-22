"""Score official Mandarin meeting test partitions with NIST parity and missed-speaker fates."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import tempfile

import pandas as pd
from evaluation.io import digest
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score,LABEL
from experiments.voxconverse_analysis import read_rttm,summarize,classify_speakers


def ali_turns(path):
    import textgrid
    out=[]
    for tier in textgrid.TextGrid.fromFile(str(path)):
        speaker=re.fullmatch(r'(?:R\d+_M\d+_)?[FMN]_SPK(\d+)',tier.name,re.I)
        if not speaker:raise ValueError(f'Unknown original speaker tier {tier.name!r}')
        for t in tier:
            if t.mark.strip():
                out.append(dict(speaker=tier.name,start=t.minTime,end=t.maxTime,text=t.mark))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',choices=['aishell4','alimeeting'],required=True);p.add_argument('--first',action='store_true',help='Score the first publisher-indexed AISHELL-4 meeting separately');a=p.parse_args()
    root=Path('results/metrics')/('beyond_der_'+a.corpus)
    idx=json.loads((root/'original_index.json').read_text())
    if a.first and a.corpus!='aishell4':raise ValueError('Single-recording register uses the AISHELL publisher index')
    if a.first:
        session=Path(sorted(idx['audio'],key=lambda f:f['path'])[0]['path']).stem
        first=root/'predictions'/(session+'.json')
        info=dict(prediction_receipts={first.name:digest(first)},protocol_sha256=digest(root/'protocol.json'))
    else:
        info=json.loads((root/'complete.json').read_text())
        if info['sessions']!=20 or digest(root/'original_index.json')!=info['original_index_sha256'] or digest(root/'protocol.json')!=info['protocol_sha256']:
            raise ValueError('Incomplete original partition')
    if a.corpus=='aishell4':
        roster={Path(f['path']).stem:Path(f['path']).stem for f in idx['audio']}
    else:
        roster={k:sorted(v)[0] for k,v in idx['selections'].items()}
    if a.first:roster={session:session}
    suffix='_first' if a.first else ''
    limit=len(roster)
    rows=[];speakers=[];text_counts={}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for session,key in sorted(roster.items()):
            path=root/'predictions'/(key+'.json')
            if digest(path)!=info['prediction_receipts'][path.name]:raise ValueError('Changed recording result')
            record=json.loads(path.read_text())
            if record['channels']!=8 or record['protocol']!=info['protocol_sha256'] or set(record['profiles'])!=set(LABEL):raise ValueError('Invalid profile')
            if a.corpus=='aishell4':
                ref=root/'references'/(session+'.rttm');truth=read_rttm(ref.read_bytes())
                import textgrid
                grid=ref.with_suffix('.TextGrid')
                for original in (grid,ref):
                    buf=original.read_bytes()
                    oid=next(f['oid'] for f in idx['annotations'] if Path(f['path']).name==original.name)
                    if hashlib.sha1(f'blob {len(buf)}\0'.encode()+buf).hexdigest()!=oid:raise ValueError('Changed annotation')
                tiers={tier.name:[iv for iv in tier if iv.mark.strip()] for tier in textgrid.TextGrid.fromFile(str(grid))}
                count=0
                for u in truth:
                    hits=[iv for iv in tiers.get(u['speaker'],[]) if max(abs(iv.minTime-u['start']),abs(iv.maxTime-u['end']))<=.00021]
                    u['text']=hits[0].mark if len(hits)==1 else None
                    count+=len(hits)==1
                text_counts[session]=dict(rttm_turns=len(truth),unique_TextGrid_matches=count)
                expected=next(x['lfs']['oid'] for x in idx['audio'] if Path(x['path']).stem==session)
            else:
                source=root/'references'/(session+'.TextGrid')
                if digest(source)!=idx['refs'][session]:raise ValueError('Changed original TextGrid')
                truth=ali_turns(source)
                ref=work/'native.rttm'
                ref.write_text(''.join(f"SPEAKER {session} 1 {u['start']:.9f} {u['end']-u['start']:.9f} <NA> <NA> {u['speaker']} <NA> <NA>\n" for u in truth))
                expected=idx['recordings'][key]
            if expected!=record['audio_sha256'] or not truth:raise ValueError('Missing original signal/labels')
            for i,t in enumerate(truth):
                t.update(utterance_id=f'{session}:{i}',duration=t['end']-t['start'],annotation_kind='original speaker interval')
            seconds=record['frames']/record['sample_rate'];uem=[[0,seconds]]
            cond=dict(dataset=a.corpus,session=session,split='test',leakage_group=session,uem=uem,utterances=truth)
            uem_file=work/'original.uem';uem_file.write_text(f'{session} 1 0 {seconds:.9f}\n')
            for profile,z in record['profiles'].items():
                m=diarization(truth,z['segments'],uem);native=nist_score(session,z,ref,uem_file,work)
                discrepancy=max(abs(m[k]-v) for k,v in native.items())
                if discrepancy>.005001:raise ValueError(f'NIST discrepancy {session} {profile} {discrepancy}')
                pred=attach_prediction(cond,key,profile,z['segments'],m)
                with gzip.open(root/'predictions'/(key+'_'+profile+'_turns.jsonl.gz'),'wt') as f:
                    for t in pred:f.write(json.dumps(t,ensure_ascii=False)+'\n')
                err=z['first_stop']-m['reference_count']
                rows.append(dict(**{k:v for k,v in m.items() if k not in ('mapping','scored_uem')},session=session,
                    profile=profile,count_bias=err,count_hit=err==0,count_within_one=abs(err)<=1,turns=len(pred),
                    miss_turns=sum(t['utterance_level_miss'] for t in pred),audio_s=seconds,first_stop=z['first_stop'],
                    feature_s=record['frontend_s']+record['decode_and_downmix_s'],model_s=z['model_s'],nist_max_abs_s=discrepancy))
                speakers.extend(dict(session=session,profile=profile,reference_count=m['reference_count'],**v) for v in classify_speakers(truth,z['segments'],m['mapping'],uem))
    frame=pd.DataFrame(rows)
    if len(frame)!=3*limit or frame.duplicated(['session','profile']).any():raise ValueError('Wrong full test cohort')
    stats=summarize(frame)
    for field in ['DER_ci_low','DER_ci_high','exact_ci_low','exact_ci_high']:
        stats[field]=stats[field].astype(object)
        stats.loc[stats.recordings<2,field]=None
    tables=Path('results/tables')/(a.corpus+suffix+'_session_scores.csv');frame.to_csv(tables,index=False)
    fate=Path('results/failure_analysis')/(a.corpus+suffix+'_speakers.csv');pd.DataFrame(speakers).to_csv(fate,index=False)
    d=dict(text_matches=text_counts,conditions=stats.to_dict('records'),sessions=len(roster),conditions_scored=len(frame),
        max_nist_difference_seconds=float(frame.nist_max_abs_s.max()),protocol_sha256=info['protocol_sha256'],
        predictions_sha256=info['prediction_receipts'] if a.first else digest(root/'complete.json'),table_sha256=digest(tables),speakers_sha256=digest(fate),
        scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),code_sha256=digest(__file__),
        scope='Three existing locally trained TA models. Eight-channel mean downmix, official full test meetings, all overlaps, zero collar. Speaker count is first stop. AISHELL text uses a unique same-speaker start/end match to the original TextGrid within 0.21ms, allowing rounded RTTM onset and duration. No pooled author benchmark claim. Recording bootstrap may underestimate cross-recording shared room/speaker effects.')
    out=root/'first' if a.first else root;out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
    print(stats.to_string(index=False),flush=True)


if __name__=='__main__':main()
