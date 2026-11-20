"""Development-only speaker-confidence calibration and frozen correction gating."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from .common import dump,load_manifest,safe_id,sha,progress
from .language_experiment import utterances,lexical_matches
from .diar_experiment import cp_scores
from .metrics import diarization


def features(words):
    return np.asarray([[float(w.get('probability') or 0),float(w.get('embedding_margin') or 0),float(w.get('embedding_margin') is None),float(w.get('embedding_top1_cosine') or 0)] for w in words],np.float64).reshape(-1,4)


def probability(x,model):
    raw=expit(((x-np.array(model['mean']))/np.array(model['scale']))@np.array(model['coef'])+model['intercept'])
    return np.interp(raw,model['isotonic_x'],model['isotonic_y'])


def gated_words(before,after,probabilities,threshold):
    if len(before)!=len(after) or any(any(a[k]!=b[k] for k in ['start','end','word']) for a,b in zip(before,after)):raise ValueError('Correction must keep text and timing fixed')
    output=copy.deepcopy(before)
    for unit in utterances(before):
        if np.mean(probabilities[unit['word_indices']])<threshold:
            for i in unit['word_indices']:output[i]['speaker']=after[i]['speaker']
    return output


def correctness(words,mapping,matches):return np.array([mapping.get(words[i]['speaker'])==speaker for i,speaker in matches.items()],bool)


def reliability(p,y):
    p=np.asarray(p);y=np.asarray(y);bins=[]
    if not len(y):return dict(n=0,brier=None,ece10=None,auroc=None,bins=[])
    for i in range(10):
        mask=(p>=i/10)&(p<((i+1)/10) if i<9 else p<=1)
        if mask.any():bins.append(dict(low=i/10,high=(i+1)/10,n=int(mask.sum()),confidence=float(p[mask].mean()),accuracy=float(y[mask].mean())))
    return dict(n=len(y),brier=float(np.mean((p-y)**2)),ece10=sum(b['n']*abs(b['confidence']-b['accuracy']) for b in bins)/len(y),
        auroc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,bins=bins)


def run(args):
    root=Path(args.run).resolve();prior=Path(args.prior).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'confidence_protocol.json').read_text());selection=json.loads((root/'protocol.json').read_text())['selection']
    data={}
    for split in ['dev','test']:
        byid={r['id']:r for r in load_manifest('notsofar',split)};rows=[]
        for s in selection[split]:
            source=prior/('notsofar_'+split)/safe_id(s['id']);meta=json.loads((source/'result.json').read_text());hyp=json.loads((source/'hypotheses.json').read_text())
            before=hyp['words']['unknown'];row=byid[s['id']];matches=lexical_matches(row['segments'],before);mapping=meta['metrics']['unknown']['mapping']
            c1=(prior/'text_correction' if split=='dev' else root/'text_test');after=json.loads((c1/'C1_words'/safe_id(s['id'])/'neighbors2_True.json').read_text())
            rows.append(dict(row=row,meta=meta,before=before,after=after,matches=matches,mapping=mapping,x=features(before),y=correctness(before,mapping,matches),c1=c1,meeting=s['meeting']))
        data[split]=rows
    train=[r for r in data['dev'] if r['meeting'] in protocol['training_meetings']];cal=[r for r in data['dev'] if r['meeting'] in protocol['calibration_meetings']]
    x=np.concatenate([r['x'][list(r['matches'])] for r in train]);y=np.concatenate([r['y'] for r in train]);scaler=StandardScaler().fit(x)
    logistic=LogisticRegression(C=1,max_iter=1000,random_state=20261116).fit(scaler.transform(x),y)
    cx=np.concatenate([r['x'][list(r['matches'])] for r in cal]);cy=np.concatenate([r['y'] for r in cal]);cp=logistic.predict_proba(scaler.transform(cx))[:,1]
    iso=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(cp,cy)
    model=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=logistic.coef_[0].tolist(),intercept=float(logistic.intercept_[0]),isotonic_x=iso.X_thresholds_.tolist(),isotonic_y=iso.y_thresholds_.tolist(),training_words=len(y),calibration_words=len(cy))
    curve=[]
    for threshold in np.linspace(0,1,11):
        n=wrong=damage=correct=0
        for r in cal:
            updated=gated_words(r['before'],r['after'],probability(r['x'],model),threshold);before=r['y'];after=correctness(updated,r['mapping'],r['matches'])
            n+=len(before);wrong+=int((~after).sum());damage+=int((before&~after).sum());correct+=int(before.sum())
        curve.append(dict(threshold=float(threshold),wder=wrong/n,damage_rate=damage/max(correct,1),matched_words=n,damaged_words=damage))
    threshold=min((r for r in curve if r['damage_rate']<=.01),key=lambda r:(r['wder'],r['threshold']))['threshold']
    dump(out/'frozen_model.json',dict(**model,selected_threshold=threshold,selection_curve=curve,protocol_sha256=sha(root/'confidence_protocol.json'),test_used_for_fit_or_threshold=False))
    results=[];pp=[];yy=[]
    for r in data['test']:
        probabilities=probability(r['x'],model);updated=gated_words(r['before'],r['after'],probabilities,threshold);before=r['y'];unconditional=correctness(r['after'],r['mapping'],r['matches']);after=correctness(updated,r['mapping'],r['matches']);valid=probabilities[list(r['matches'])]
        n=len(before);quality=reliability(valid,before);pp.extend(valid.tolist());yy.extend(before.tolist())
        original=json.loads((r['c1']/'C1_metrics'/safe_id(r['row']['id'])/'neighbors2_True.json').read_text())
        scored=cp_scores(r['row'],updated)
        result=dict(meeting=r['meeting'],session=r['row']['id'],matched_words=n,matching_coverage=n/max(len(r['before']),1),
            changed_words_unconditional=sum(a['speaker']!=b['speaker'] for a,b in zip(r['before'],r['after'])),
            changed_words_gated=sum(a['speaker']!=b['speaker'] for a,b in zip(r['before'],updated)),
            wder_before=float(np.mean(~before)) if n else None,wder_unconditional=float(np.mean(~unconditional)) if n else None,wder_gated=float(np.mean(~after)) if n else None,
            baseline_correct=int(before.sum()),unconditional_damaged=int((before&~unconditional).sum()),gated_damaged=int((before&~after).sum()),
            unconditional_repaired=int((~before&unconditional).sum()),gated_repaired=int((~before&after).sum()),reliability=quality,
            cpwer_before=r['meta']['metrics']['unknown']['cpwer'],cpwer_unconditional=original['cpwer'],cpwer_gated=scored['cpwer'],
            word_interval_der=diarization(r['row']['segments'],updated,r['row']['num_samples']/r['row']['sample_rate']),
            threshold=threshold,compute_note='Post-inference gating; model responses already generated, so no decoding-time savings claimed')
        dest=out/safe_id(r['row']['id']);dump(dest/'result.json',result);dump(dest/'words.json',updated);results.append(result);progress('confidence_test',meeting=r['meeting'])
    dump(out/'reliability.json',reliability(pp,yy));dump(out/'completion.json',dict(status='completed',test_meetings=len(results),expected=len(selection['test']),selected_threshold=threshold,model_sha256=sha(out/'frozen_model.json'),conditional_reference='Only reference-matched recognized words have speaker-correctness labels; unmatched words and missed speech are outside calibration target'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);p.add_argument('--output',required=True);run(p.parse_args())
