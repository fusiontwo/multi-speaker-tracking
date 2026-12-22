"""Tabular metrics only. No rendering. Every run keeps its own split and checkpoint digest."""
from pathlib import Path
import csv,json,numpy as np
from v9.freeze import sha
dest=Path('results/figure_data/obs4_extend')
def tab(p):return list(csv.DictReader(open(p)))
def write(k,rows):
 with (dest/(k+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
runs=[];summary=[];paired=[];bucket=[];cost=[];checks=[]
for v in ['v9','v10','v11']:
 for parent in sorted(Path(v,'results').glob('*/summary.csv')):
  ds=parent.parent.name
  manifest={'n01':'results/raw/nemo_N01_0.32.npz','aishell':'data/splits/real_test.jsonl','fresh':'v11/configs/fresh.json','ami':'v11/ami/ami.json','shift':'v9/configs/shift.json'}.get(ds,'v9/configs/test.json')
  rows={r['model']:r for r in tab(parent)}
  ctrl='B_gate' if v=='v11' else 'B'
  recs=tab(parent.parent/'paired.csv')
  meta=dict(experiment=v+'_'+ds,dataset=ds,manifest=manifest,source_sha256=sha(manifest),checkpoint_list=sha(Path(v,'configs','archived.sha256' if v=='v11' else 'frozen.sha256')))
  for key,row in rows.items():
   assert int(row['err'])==sum(int(row[k]) for k in ['fa','conf','miss'])
   assert int(row['net'])==int(row['recovered'])-int(row['damage'])-int(row['fp'])
   if key.startswith('route'):assert not int(row['damage'])
   delta=float(row['DER'])-float(rows['nemotron']['DER'])
   summary.append(dict(**meta,mode='ORACLE' if key.startswith('ORACLE') else 'replay',delta_pp=100*delta,relative_pct=100*delta/float(rows['nemotron']['DER']),**row))
  for row in recs:paired.append(dict(**meta,**row))
  if (parent.parent/'conditions.csv').exists():
   for row in tab(parent.parent/'conditions.csv'):bucket.append(dict(**meta,**row))
  for k in ['nemotron',ctrl,'attn_gate' if v=='v11' else 'attn','tuned']:
   a=[r for r in recs if r['model']=='route'];b=[r for r in recs if r['model']==k]
   assert [r['id'] for r in a]==[r['id'] for r in b]
   for group in ['recording','room']:
    names=[r['id'] if group=='recording' else (r['id'].split('S0')[0] if ds=='aishell' else r['room']) for r in a]
    n=len(set(names))
    if n==1 or (group=='room' and n==len(names)):continue
    if ds=='aishell' and group=='room':assert n==5
    w=np.random.default_rng(411).multinomial(n,np.full(n,1/n),size=5000)@(np.unique(names)[:,None]==names)
    ref=np.array([int(r['ref']) for r in a])
    err=np.array([int(r['err'])-int(s['err']) for r,s in zip(a,b)])
    lo,hi=np.percentile((w@err)/(w@ref)*100,[2.5,97.5])
    checks.append(dict(**meta,control=k,unit=group,clusters=n,lo=lo,delta=100*err.sum()/ref.sum(),hi=hi))
  route=tab(parent.parent/'routing.csv')
  total=lambda k:sum(float(r[k]) for r in route)
  scores=[100*float(rows[k]['DER']) for k in ['route','route42','route73']]
  runs.append(dict(**meta,blocks=total('n'),gate=total('chosen') if 'chosen' in route[0] else total('n'),different=total('different'),correct=total('correct'),wins=total('win'),losses=total('loss'),utility_sum=total('achieved'),fixed_sum=total('B'),oracle_sum=total('oracle'),seed13=scores[0],seed42=scores[1],seed73=scores[2],mean=np.mean(scores),variance=np.var(scores,ddof=1)))
  print(v,ds,*[round(float(rows[k]['DER'])*100,4) for k in ['nemotron','route',ctrl,'ORACLE','ORACLE_skip']],*[round(float(rows['route'][k])*100,3) if rows['route'][k] else 'N/A' for k in ['Recovery','SetDamage','Net','Weak']],round(int(rows['route']['fp'])/100,2))
for file in sorted(Path('.').glob('v*/results/paced*.json')):
 r=json.load(open(file))
 cost.append(dict(path=str(file),**{k:r[k] for k in ['complete','steps','late','dropped_10ms','compute_rtf','wall_rtf','maxrss']},**{f'{k}_{j}':t for k in ['compute_ms','e2e_ms','queue_ms'] for j,t in zip([50,95,99],r[k])}))
for key,table in [('runs',runs),('models',summary),('paired',paired),('conditions',bucket),('timing',cost),('paired_intervals',checks)]:write(key,table)
