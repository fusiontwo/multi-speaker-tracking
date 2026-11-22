"""Score the SC and NSD hypotheses against the identical native organizer word timeline."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from evaluation.records import ground_truth_records
from experiments import notsofar_original_word_scorer as organizer
from experiments.notsofar_word_attribution import score_meeting
from scripts.notsofar_challenge_roster import MANIFEST
from scripts.serial_experiments import save

OUT=Path('results/metrics/notsofar_challenge_sc_nsd')
NATIVE=Path('results/metrics/notsofar_native_whisper')


def read(p):
    return json.loads(p.read_text())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first-pair',action='store_true')
    a=ap.parse_args()
    native=NATIVE/a.split;comp=OUT/a.split
    wp=native/('first_pair.json' if a.first_pair else 'inference_complete.json')
    sp=comp/('first_pair.json' if a.first_pair else 'completion.json')
    wr,sr=read(wp),read(sp);keys=sorted(wr['receipts'])
    if set(keys)!=set(sr['receipts']):raise ValueError('Different speech/ASR cohorts')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    folder=comp/('scores_first_pair' if a.first_pair else 'scores');folder.mkdir(exist_ok=True)
    data=[];evidence={}
    for key in keys:
        sid,device=key.split('/');w=native/key;d=comp/key;tmp=d/'words';tmp.mkdir(exist_ok=True)
        s=sessions[sid]
        if digest(w/'complete.json')!=wr['receipts'][key] or digest(d/'complete.json')!=sr['receipts'][key]:
            raise ValueError('Invalid input receipt')
        record=read(d/'complete.json');ws=read(w/'complete.json')
        if record['source_sha256']!=ws['input_sha256'] or digest(d/'profiles.json')!=record['files']['profiles.json']:raise ValueError('Microphones differ')
        for fname in ['ctm.jsonl','complete.json']:
            target=tmp/fname
            if not target.exists():os.link(w/fname,target)
            if digest(target)!=digest(w/fname):raise ValueError('Frozen word sequence changed')
        profiles=read(d/'profiles.json')
        score_meeting(tmp,s,profiles,{r['utterance_id']:r for r in ground_truth_records(s)})
        pub=comp/'organizer'/device
        with patch.object(organizer,'OUT',pub):organizer.grade(tmp,s,profiles)
        org=pub/a.split/sid/'scores.json';evidence[key]={'official':digest(org),'word_timed':digest(tmp/'word_scores.json')}
        diar=read(d/'metrics.json');timed=read(tmp/'word_scores.json')
        for v in read(org)['conditions']:
            name=v['profile'];t=timed['conditions'][name];m=diar[name]
            data.append(dict(session=sid,device=device,profile=name,reference_speakers=m['reference_count'],estimated=m['predicted_count'],
                ref_s=m['reference_speaker_seconds'],miss_s=m['miss_seconds'],confusion_s=m['confusion_seconds'],fa_s=m['false_alarm_seconds'],
                JER=m['JER'],count_AE=abs(m['reference_count']-m['predicted_count']),organizer_errors=v['tc_errors'],organizer_words=v['tc_words'],
                timed_errors=t['tcpWER']['errors'],timed_words=t['tcpWER']['length'],max_nist_s=m['max_abs_nist_error_s'],
                source_seconds=ws['source_seconds'],asr_seconds=ws['seconds'],diarizer_seconds=record['seconds'] if name=='SC_initialized_NSD' else read(d/'sc_metadata.json')['seconds']))
    df=pd.DataFrame(data);table=folder/'device_metrics.csv';df.to_csv(table,index=False)
    def rates(z):
        return np.stack([(z[...,0]+z[...,1]+z[...,2])/z[...,3],z[...,4]/z[...,5],z[...,6]/z[...,7]],axis=-1)
    result=[]
    for name,g in df.groupby('profile'):
        by=g.groupby('session')[['miss_s','confusion_s','fa_s','ref_s','organizer_errors','organizer_words','timed_errors','timed_words']].sum().to_numpy()
        sample=by[np.random.default_rng(2026).integers(0,len(by),(2000,len(by)))].sum(1)
        total=by.sum(0)
        result.append(dict(profile=name,meetings=len(by),devices=len(g),reference_words=int(total[5]),DER=float(rates(total)[0]),
            organizer_tcpWER=float(rates(total)[1]),timed_tcpWER=float(rates(total)[2]),
            paired_meeting_CI95=dict(zip(['DER','organizer_tcpWER','timed_tcpWER'],np.quantile(rates(sample),[.025,.975],axis=0).T.tolist())) if len(by)>1 else None,
            mean_device_JER=g.JER.mean(),mean_device_count_AE=g.count_AE.mean(),peak_nist_difference_s=g.max_nist_s.max(),
            combined_stage_RTF=(g.asr_seconds.sum()+g.diarizer_seconds.sum())/g.source_seconds.sum()))
    save(folder/'summary.json',dict(devices=len(keys),meetings=df.session.nunique(),profiles=result,sources={str(p):digest(p) for p in [wp,sp]},
        table_sha256=digest(table),receipts=evidence,code_sha256=digest(__file__),scope='Same original unseparated channel and frozen native Whisper words for SC and SC+NSD. Model initialization differs from original RTM. Stage RTF adds recorded ASR and diarizer times; model loading, scoring and selection are separately scoped.'))


if __name__=='__main__':main()
