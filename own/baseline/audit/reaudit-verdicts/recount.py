import csv, collections, json, sys, math
def load(p):
    return list(csv.DictReader(open(p, newline='')))
after = load('snap/master_after.csv'); before = load('snap/master_before.csv')
def f(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except: return None
def recount(rows):
    conds = collections.OrderedDict()
    for r in rows: conds.setdefault(r['condition_id'], []).append(r)
    out = {}
    for cid, rs in conds.items():
        ok_a = ok_b = True; meas = True; detail=[]
        for r in rs:
            p=f(r['published_score']); a=f(r['environment_a_score']); b=f(r['environment_b_score']); t=f(r['allowed_tolerance'])
            m=r['metric']
            # registered tolerance by rule: 0.10 for % metrics, 0.01 for MAE
            rule_t = 0.01 if 'mae' in m.lower() else 0.10
            if p is None or a is None or b is None:
                meas=False; detail.append((m,p,a,b,t,rule_t,'missing')); continue
            da=abs(a-p); db=abs(b-p)
            ia = da <= rule_t + 1e-12; ib = db <= rule_t + 1e-12
            ok_a &= ia; ok_b &= ib
            detail.append((m,p,a,b,t,rule_t,round(a-p,6),round(b-p,6)))
        out[cid] = dict(model=rs[0]['model'], dataset=rs[0]['dataset'], cond=rs[0]['evaluation_condition'], split=rs[0]['split'],
                        nmetrics=len(rs), measured=meas, within=meas and ok_a and ok_b,
                        statuses=sorted(set(r['status'] for r in rs)), audit=sorted(set(r.get('audit_verdict','') for r in rs)),
                        posthoc=sorted(set(r.get('post_hoc_decisions','') for r in rs)), detail=detail,
                        tol_col=sorted(set(r['allowed_tolerance'] for r in rs)),
                        protocol_verified=sorted(set(r['protocol_verified'] for r in rs)),
                        dataset_verified=sorted(set(r['dataset_verified'] for r in rs)),
                        wa=sorted(set(r['within_tolerance_a'] for r in rs)), wb=sorted(set(r['within_tolerance_b'] for r in rs)))
    return out
A = recount(after); B = recount(before)
print('conditions', len(A), len(B))
within = [c for c,v in A.items() if v['within']]
print('numerically within tol (both envs, all metrics):', len(within))
by = collections.Counter(A[c]['model'] for c in within); print(by)
for c in within:
    v=A[c]; print(c, v['model'], v['dataset'], '|', v['cond'][:60], '|', v['statuses'], v['audit'], 'tolcol', v['tol_col'])
print()
print('PASS in table now:')
for c,v in A.items():
    if 'PASS' in v['statuses']:
        print(c, v['model'], v['dataset'], v['cond'][:50], v['within'], v['detail'])
# status changes
print('\nChanged statuses:')
ch = []
for c in A:
    sa = A[c]['statuses']; sb = B[c]['statuses'] if c in B else None
    if sa != sb:
        ch.append(c); print(c, A[c]['model'], A[c]['dataset'], A[c]['cond'][:40], sb, '->', sa, A[c]['audit'], 'within', A[c]['within'], 'within_before', B[c]['within'])
print(len(ch), 'changed')
# value changes
print('\nMeasured value changes:')
for c in A:
    if c not in B: print('new', c); continue
    da=[(d[0],d[2],d[3]) for d in A[c]['detail']]; db=[(d[0],d[2],d[3]) for d in B[c]['detail']]
    if da!=db: print(c, A[c]['model'], A[c]['dataset'], A[c]['cond'][:40], db, '->', da)
# mismatch between table within flags and my calc
print('\nTable within flags vs mine:')
for c,v in A.items():
    for d,r in zip(v['detail'], [r for r in after if r['condition_id']==c]):
        pass
json.dump({c:{k:v[k] for k in v if k!='detail'}|{'detail':[list(map(str,d)) for d in v['detail']]} for c,v in A.items()}, open('recount_after.json','w'), indent=1)
