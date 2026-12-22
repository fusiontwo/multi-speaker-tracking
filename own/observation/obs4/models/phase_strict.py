"""Strict second-ID, exact-set harm and actual policy utility, post hoc only."""
from collections import defaultdict
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import sys,json,csv
import numpy as np
from models.nemo_score import reference

RAW=Path("results/raw")
KEEP=['nemotron','tuned','posterior','acoustic','attention','full','efficient','raw','no_phase','fixed',
      'm5_13','m5_42','m5_73','m6_13','m6_42','m6_73','m5_13_force','m6_13_force',
      'best_fixed_same_gate','same_groupB','same_mode','same_random','same_energy','same_coherence',
      'fixed_action0','fixed_action1','fixed_action2','fixed_action3']

def clips(dataset):
    if dataset in ('N01','N11'):
        if dataset=='N01':
            mask,y,_=reference(272701,False)
        else:
            with np.load(RAW/'nemo_N11_ref.npz') as d:mask,y=d['mask'],d['y']
        with np.load(RAW/f'evidence_{dataset}.npz') as d:
            yield dataset,y,mask,read(d)
    elif dataset=='prefix':
        from training.features import annotation
        for line in Path('data/splits/real_test.jsonl').read_text().splitlines():
            row=json.loads(line)
            name='prefix_'+row['id']
            y=annotation(row)[0][:3000]
            with np.load(RAW/f'evidence_{name}.npz') as d:
                yield name,y,np.ones(len(y),bool),read(d)
    else:
        assert dataset=='confirm'
        for i in range(16):
            name=f'confirm_{i:04}'
            with np.load(RAW/f'audio_{name}.npz') as f:labels=f['y']
            with np.load(RAW/f'evidence_{name}.npz') as d:data=read(d)
            for j,y in enumerate(labels):
                yield name+f'_{j}',y,np.ones(len(y),bool),{k:z[24*j:24*(j+1)] for k,z in data.items()}

def read(d):
    preds={k:d['prediction_'+k] for k in KEEP}
    for k in ('m5_13','m6_13','m5_42','m5_73','m6_42','m6_73'):
        preds[k+'_a']=d[k+'_a']
    return preds

def score(name,y,mask,data):
    def pred(k):
        return np.unpackbits(data[k].reshape(-1,1)[:len(mask)][mask],axis=-1).astype(bool)
    b=pred('nemotron')
    i,j=linear_sum_assignment(-(y.astype('f').T@b.astype('f')))
    ref=np.zeros_like(b)
    ref[:,j]=y[:,i]
    r=y.sum(1)
    k=b.sum(1)
    old=(ref&b).sum(1)
    exact=(old==r)&(k==r)
    strict=(r==2)&(k==1)&(old==1)
    nonmiss=(r==1)&(old==1)&(k==1)
    empty=(r==0)&(k==0)
    common=(r>0)&exact
    strict_mappable=strict&(ref.sum(1)==2)
    for model in KEEP:
        h=pred(model)
        add=h&~b
        rec=(ref&add).sum(1)
        fp=add.sum(1)-rec
        assert not (b&~h).any()
        active=h.sum(1)
        changed=(add.any(1))
        damage=exact&changed
        extra=(active-r).clip(min=0)-(k-r).clip(min=0)
        reduction=np.maximum(r,k)-old-(np.maximum(r,active)-(ref&h).sum(1))
        assert np.array_equal(rec-extra,reduction)
        if model+'_a' in data:
            gate=data[model+'_a']
        elif model.startswith(('best_fixed_same_gate','same_')):
            gate=data['m5_13_a']
        else:
            gate=np.ones(len(data[model]),int)
        service=np.repeat(gate>=0,24)[:len(mask)][mask]
        assert not np.any(changed&~service)
        yield dict(name=name,model=model,frames=len(y),ref=int(r.sum()),base_error=int((np.maximum(r,k)-old).sum()),
                   eligible=int(strict.sum()),mappable=int(strict_mappable.sum()),served=int((strict&service).sum()),
                   second_tp=int(rec[strict].sum()),second_fp=int(fp[strict].sum()),single=int(nonmiss.sum()),
                   single_fp=int(fp[nonmiss].sum()),single_damage=int(changed[nonmiss].sum()),
                   clean=int(exact.sum()),harm=int(damage.sum()),clean_active=int(common.sum()),
                   harm_active=int(damage[common].sum()),clean_silent=int(empty.sum()),harm_silent=int(damage[empty].sum()),
                   rec=int(rec.sum()),fp=int(fp.sum()),delta_err=int(reduction.sum()),excess=int(extra.sum()),
                   service=int(service.sum()))

def metrics(rows):
    z={k:sum(row[k] for row in rows) for k in rows[0] if k not in ('model','name')}
    def frac(a,b):
        return a/b if b else None
    rt=z['second_tp']
    fa=z['second_fp']
    return dict(**z,second_recall=frac(rt,z['eligible']),second_precision=frac(rt,rt+fa),
                paired_pressure_precision=frac(rt,rt+fa+z['single_fp']),second_if_served=frac(rt,z['served']),
                second_service=frac(z['served'],z['eligible']),single_harm=frac(z['single_damage'],z['single']),
                damage_rate=frac(z['harm'],z['clean']),voice_damage=frac(z['harm_active'],z['clean_active']),
                silence_damage=frac(z['harm_silent'],z['clean_silent']),
                fixed_der_gain=frac(z['delta_err'],z['ref']),fixed_der=frac(z['base_error']-z['delta_err'],z['ref']),
                actual_utility=frac(z['delta_err']-.25*z['harm']-.12*z['fp'],z['frames']),
                net_per_ref=frac(z['rec']-z['fp'],z['ref']))

def main():
    result={}
    for dataset in sys.argv[1:] or ['N01','N11','confirm']:
        per=defaultdict(list)
        for info in clips(dataset):
            for row in score(*info):
                per[row['model']].append(row)
        with (RAW/f'phase_strict_{dataset}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(per['nemotron'][0]))
            writer.writeheader()
            for group in per.values():writer.writerows(group)
        result={k:metrics(v) for k,v in per.items()}
        (RAW/f'phase_strict_{dataset}.json').write_text(json.dumps(result,indent=2)+'\n')
        for k in ['nemotron','full','m5_13','m6_13','best_fixed_same_gate','same_groupB']:
            d=result[k]
            print(dataset,k,*[d[t] for t in ['eligible','second_tp','second_fp','single_fp','harm','clean','fixed_der','actual_utility']])

if __name__=='__main__':
    main()
