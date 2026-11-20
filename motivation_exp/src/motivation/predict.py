"""Small, explicitly conditional recoverability screen; leave one meeting out."""
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from .common import ROOT,dump,provenance

def main():
    rows=[];scenes={s['id']:s for s in json.loads((ROOT/'data/icsi/scenes.json').read_text())}
    for p in sorted((ROOT/'results/real').glob('*_recovery.json')):
        r=json.loads(p.read_text())
        if 'rows' not in r:continue
        scene=scenes[r['scene']];refs={s['id']:s for s in scene['segments']}
        for s in r['rows']:
            a=s['actions']['local_ch0'];b=s['actions']['oracle_speaker_gss'];u=refs[s['id']]
            rows.append(dict(id=s['id'],scene=scene['id'],meeting=scene['meeting'],confidence=a['avg_logprob'],
                no_speech=a['no_speech_prob'],duration=u['end']-u['start'],predicted_words=len(a['text'].split()),
                risk=1-a['success'],recoverable=int(not a['success'] and b['success']),harm=int(a['success'] and not b['success']),cost=b['seconds']))
    df=pd.DataFrame(rows);features=['confidence','no_speech','duration','predicted_words'];x=df[features].to_numpy()
    x[:,2:]=np.log1p(x[:,2:]);out={}
    for target in ['risk','recoverable','harm']:
        predictions=np.zeros(len(df));folds=[]
        for meeting in sorted(df.meeting.unique()):
            test=(df.meeting==meeting).values;train=~test;y=df[target].values
            if len(set(y[train]))<2:predictions[test]=y[train].mean()
            else:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=41))
                model.fit(x[train],y[train]);predictions[test]=model.predict_proba(x[test])[:,1]
            folds.append(dict(test_meeting=meeting,train_n=int(train.sum()),test_n=int(test.sum())))
        df[f'pred_{target}']=predictions;y=df[target].values
        out[target]=dict(prevalence=float(y.mean()),roc_auc=float(roc_auc_score(y,predictions)),
            average_precision=float(average_precision_score(y,predictions)),brier=float(brier_score_loss(y,predictions)),folds=folds)
    df.to_csv(ROOT/'results/recoverability_predictions.csv',index=False)
    out['confidence_only']={target:dict(roc_auc=float(roc_auc_score(df[target],-df.confidence)),
        average_precision=float(average_precision_score(df[target],-df.confidence))) for target in ['risk','recoverable']}
    out['provenance']=provenance({'features':features,'split':'leave-one-meeting-out; speakers can recur across meetings',
        'scope':'Oracle utterance candidates and oracle-speaker GSS actions. Not deployable discovery. No hyperparameter search.'})
    dump(ROOT/'results/recoverability_prediction_metrics.json',out);print(json.dumps(out,indent=2))

if __name__=='__main__':main()
