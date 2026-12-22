"""Validation-only negative controls for M5/M6. No test access or tuning."""
import json
from pathlib import Path
import torch
import numpy as np
from models.policy import Policy,decide

def run(name,kind):
    ck=torch.load(f'checkpoints/{name}.pt',map_location='cpu',weights_only=True)
    model=Policy(ck['contrast'])
    model.load_state_dict(ck['model'])
    model.eval()
    best=json.loads(Path('configs/best_action.json').read_text())['best']
    with np.load(f'results/raw/teacher_{kind}_dev.npz') as d:
        x=d['obs']
        u=d['utility'].sum(-1)
    a,g,_,_=decide(model,x)
    gate=(g.max(-1)-.001)>ck['sel']['floor']
    def actual(idx):
        return u[np.arange(len(u)),idx]
    def base(score):
        return float(score.mean())
    def same(score):
        return float((score*gate).mean())
    # Preserve action frequencies in the served subset, decorrelate decisions from blocks.
    fixed=u[:,best]
    switch=actual(a)
    shuffled=(u[gate].mean(0)*np.bincount(a[gate],minlength=4)).sum()/len(gate)
    # Preserve original service mask, perturb only the scout input. The selector still
    # receives Nemotron and PhaseCoder context. This is a destructive ablation, not a new policy.
    rng=np.random.default_rng(2026)
    swaps=[];changes=[];scout_flips=[]
    x1=x.copy()
    for _ in range(12):
        x1[:,:18]=x[rng.permutation(len(x)),:18]
        b=decide(model,x1)[0]
        swaps.append(same(actual(b)))
        changes.append((a!=b).mean())
        scout_flips.append((a//2!=b//2).mean())
    # Keep suppression mode and replace group. Keep group and replace suppression mode.
    return dict(n=len(x),service=base(gate),fixed=base(fixed),always=base(switch),same_gate_fixed=same(fixed),
                learned=same(switch),same_gate_random=float(shuffled),same_gate_shuffle_scout=float(np.mean(swaps)),
                groupA=same(actual(a%2)),groupB=same(actual(a%2+2)),
                residual=same(actual(a//2*2)),raw=same(actual(a//2*2+1)),
                scramble_change=float(np.mean(changes)),scramble_group_change=float(np.mean(scout_flips)),
                proportions=(np.bincount(a,minlength=4)/len(x)).tolist())
if __name__=='__main__':
    out={}
    for method in ('m5','m6'):
        for dataset in ('real','synth'):
            rows=[run(f'{method}_{seed}',dataset) for seed in (13,42,73)]
            out[method+'_'+dataset]=rows
            print(method,dataset,{k:np.round(np.mean([r[k] for r in rows],axis=0),6).tolist() for k in rows[0]})
    Path('results/raw/phase_gatecheck.json').write_text(json.dumps(out,indent=2)+'\n')
