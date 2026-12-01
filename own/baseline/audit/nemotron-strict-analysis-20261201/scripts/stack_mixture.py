"""Illustrative spread model built only from stored outputs (CPU; no score is fitted, nothing is selected).

Input: out/stack_spread.json (per-meeting error seconds and speaker counts of every stored run).
Model (an assumption, stated with the result): for each meeting, the outcome of an unseen CUDA stack / GPU is one of the outcomes
already observed for that meeting on the three distinct numeric stacks (A cu13, B cu12, T28 torch 2.8.0; T28a and T28b are
bitwise identical and count once), drawn uniformly and independently across meetings. Meetings are processed as independent
rows of one batch, so cross-meeting independence is plausible but not proven; three stacks under-sample the true spread.
Reported per condition: mean, standard deviation and 5-95 % range of corpus DER and SCA, the probability that one run is
inside the 0.10 DER tolerance and has the card's SCA/MAE, and the probability that two independent runs both are.
Usage: python -I stack_mixture.py IN_stack_spread.json OUT.json
"""
import json
import sys

import numpy as np

rng = np.random.default_rng(20261201)
N = 200_000
data = json.load(open(sys.argv[1]))
out = {}
for cond, v in data.items():
    card = v['card']
    stacks = [k for k in ('A_cu13', 'B_cu12', 'T28a_torch280', 'T28b_torch280') if k in v['runs']]
    if 'T28a_torch280' in stacks and 'T28b_torch280' in stacks:
        stacks.remove('T28b_torch280')  # bitwise-identical second installation of the same stack
    uids = sorted(v['per_meeting'])
    ref_s = np.array([v['per_meeting'][u]['ref_s'] for u in uids])
    # error seconds per meeting and stack = DER% * ref / 100
    err = np.array([[v['per_meeting'][u][s]['DER'] * v['per_meeting'][u]['ref_s'] / 100 for s in stacks] for u in uids])
    ok = np.array([[v['per_meeting'][u][s]['hyp_spk'] == v['per_meeting'][u]['ref_spk'] for s in stacks] for u in uids], float)
    ae = np.array([[abs(v['per_meeting'][u][s]['hyp_spk'] - v['per_meeting'][u]['ref_spk']) for s in stacks] for u in uids], float)
    pick = rng.integers(0, len(stacks), size=(N, len(uids)))
    rows = np.arange(len(uids))
    der = 100 * err[rows, pick].sum(1) / ref_s.sum()
    sca = 100 * ok[rows, pick].mean(1)
    mae = ae[rows, pick].mean(1)
    inside = (np.abs(der - card['DER']) <= 0.10) & (np.abs(sca - card['SCA']) < 1e-9) & (np.abs(mae - card['MAE']) < 1e-9)
    inside_der = np.abs(der - card['DER']) <= 0.10
    p1 = float(inside.mean())
    out[cond] = dict(stacks=stacks, meetings=len(uids),
                     meetings_whose_outcome_differs_across_stacks=int((np.ptp(err, axis=1) > 1e-9).sum()),
                     DER_mean=round(float(der.mean()), 4), DER_std=round(float(der.std()), 4),
                     DER_p05_p95=[round(float(np.percentile(der, 5)), 4), round(float(np.percentile(der, 95)), 4)],
                     card_DER=card['DER'], card_DER_percentile=round(float((der < card['DER']).mean() * 100), 1),
                     SCA_values=sorted({round(float(x), 2) for x in np.unique(sca)}), SCA_card=card['SCA'],
                     P_one_run_DER_inside_0_10=round(float(inside_der.mean()), 4),
                     P_one_run_all_card_metrics=round(p1, 4), P_two_independent_runs_all_card_metrics=round(p1 * p1, 4))
    print(cond, out[cond]['DER_mean'], '+-', out[cond]['DER_std'], out[cond]['DER_p05_p95'], 'card', card['DER'],
          'pct', out[cond]['card_DER_percentile'], 'P1', out[cond]['P_one_run_all_card_metrics'], 'P2',
          out[cond]['P_two_independent_runs_all_card_metrics'], flush=True)
json.dump(dict(model=__doc__, seed=20261201, draws=N, conditions=out), open(sys.argv[2], 'w'), indent=1)
