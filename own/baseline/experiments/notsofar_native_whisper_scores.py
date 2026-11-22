"""Apply both frozen word scorers to timestamped native organizer ASR and matched array identities."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from evaluation.records import ground_truth_records
from experiments import notsofar_original_word_scorer as organizer
from experiments.notsofar_word_attribution import score_meeting
from scripts.notsofar_challenge_roster import MANIFEST,OUT as DEVICES
from scripts.serial_experiments import save

ROOT=Path('results/metrics/notsofar_native_whisper')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first-pair',action='store_true');a=ap.parse_args()
    base=ROOT/a.split;out=base/('scores_first_pair' if a.first_pair else 'scores');out.mkdir(exist_ok=True)
    native=base/('first_pair.json' if a.first_pair else 'inference_complete.json')
    inputs=json.loads(native.read_text())
    expected=2 if a.first_pair or a.split=='dev' else 160
    if len(inputs['receipts'])!=expected:raise ValueError('Incomplete native ASR population')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    results=[];seals={}
    for key,source_sha in inputs['receipts'].items():
        sid,device=key.split('/');s=sessions[sid];where=base/key
        if digest(where/'complete.json')!=source_sha:raise ValueError('Changed native ASR words')
        choices={'single_stream':[],'reference_activity':s['utterances']}
        if a.split=='test':
            d=DEVICES/'predictions'/key;p=d/'profiles.json'
            seal=json.loads((d/'complete.json').read_text())
            if digest(p)!=seal['files']['profiles.json']:raise ValueError('Mismatched device identity or diarizer outputs')
            choices.update({name:pred['segments'] for name,pred in json.loads(p.read_text()).items()})
        char={r['utterance_id']:r for r in ground_truth_records(s)}
        score_meeting(where,s,choices,char)
        original=base/'organizer'/device
        with patch.object(organizer,'OUT',original):organizer.grade(where,s,choices)
        org=original/a.split/sid/'scores.json';timed=where/'word_scores.json'
        both=json.loads(org.read_text())['conditions']
        timed_scores=json.loads(timed.read_text())['conditions']
        for r in both:
            name=r['profile'];time_res=timed_scores[name]
            results.extend([dict(session=sid,device=device,profile=name,metric=metric,errors=int(errors),words=int(words)) for metric,errors,words in [
                ('organizer tcpWER',r['tc_errors'],r['tc_words']),('organizer tcorcWER',r['orc_errors'],r['orc_words']),
                ('timed cpWER',time_res['cpWER']['errors'],time_res['cpWER']['length']),
                ('timed tcpWER',time_res['tcpWER']['errors'],time_res['tcpWER']['length'])]])
        seals[key]={'organizer':digest(org),'timed':digest(timed)}
        print('scored',key,len(seals),expected,flush=True)
    data=pd.DataFrame(results);data.to_csv(out/'device_scores.csv',index=False)
    summary=[]
    for (name,metric),group in data.groupby(['profile','metric']):
        z=group.groupby('session')[['errors','words']].sum().to_numpy()
        samp=z[np.random.default_rng(2026).integers(0,len(z),(2000,len(z)))].sum(1);total=z.sum(0)
        summary.append(dict(profile=name,metric=metric,errors=int(total[0]),words=int(total[1]),rate=total[0]/total[1],meetings=len(z),
            CI95=np.quantile(samp[:,0]/samp[:,1],[.025,.975]).tolist() if len(z)>1 else None))
    compare=[]
    for key in seals:
        sid,device=key.split('/')
        kaldi=Path('results/metrics/notsofar_timed_asr')/a.split/sid/'complete.json'
        kaldi_score=Path('results/metrics/notsofar_organizer_asr')/a.split/sid/'scores.json'
        if not kaldi_score.is_file() or not kaldi.is_file():continue
        kr=json.loads(kaldi.read_text());wr=json.loads((base/key/'complete.json').read_text())
        if kr['device']!=device:continue
        if kr['source_sha256']!=wr['input_sha256']:raise ValueError('Recognizer comparison input mismatch')
        ko=json.loads(kaldi_score.read_text())
        if ko['ref_sha256']!=sessions[sid]['annotation_sha256']:raise ValueError('Reference transcript changed')
        for row in ko['conditions']:
            name=row['profile']
            if name not in ('single_stream','reference_activity'):continue
            group=data[(data.session==sid)&(data.device==device)&(data.profile==name)&(data.metric=='organizer tcpWER')]
            if len(group)!=1 or group.iloc[0].words!=row['tc_words']:raise ValueError('Different organizer denominator')
            compare.append(dict(session=sid,device=device,profile=name,reference_words=row['tc_words'],kaldi_errors=row['tc_errors'],
                native_whisper_errors=int(group.iloc[0].errors),kaldi_receipt_sha256=digest(kaldi_score),input_sha256=wr['input_sha256']))
    comparison=out/'same_waveform_backends.csv'
    pd.DataFrame(compare).to_csv(comparison,index=False)
    save(out/'summary.json',dict(devices=expected,meetings=data.session.nunique(),conditions=summary,source_sha256=digest(native),
        kaldi_comparison_sha256=digest(comparison),kaldi_matched_devices=len(set((x['session'],x['device']) for x in compare)),
        scores=seals,table_sha256=digest(out/'device_scores.csv'),scorer_sha256=digest(__file__),
        scope='Unseparated reference channel of each registered device, organizer native Large-v3 recognizer. Raw, local estimated, and oracle activity attribution of the same words where available. Both devices share speech and references. Full speaker-adapted MCA extraction remains outstanding.'))

if __name__=='__main__':main()
