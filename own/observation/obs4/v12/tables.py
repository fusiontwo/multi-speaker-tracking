"""Paper data only. No plotting or rendering."""
from pathlib import Path
import csv,hashlib,json,numpy as np
out=Path('results/figure_data/obs4_risk')
out.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,rows):
    assert rows
    with (out/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def read(path):return list(csv.DictReader(path.open()))
summary=[];ci=[];raw=[];runs=[];pace=[];controls=[];diagnosis=[]
for version in ['v12','v13','v14']:
    root=Path(version)
    lock=sha(root/'configs/frozen.sha256')
    for job in ['primary','segments','css','uma','uma_lex','uma_uncut','n01','fresh','ov30']:
        path=root/'results'/job
        if not path.exists():continue
        meta=dict(version=version,dataset=job,frozen_sha=lock,head13=sha(root/'ckpt/full13.pt'))
        result=read(path/'summary.csv')
        vals={r['model']:float(r['DER']) for r in result}
        for r in result:
            base=vals['nemotron'];delta=float(r['DER'])-base
            mode='ORACLE' if r['model'].startswith('ORACLE') else 'bounded replay'
            summary.append(dict(**meta,**r,mode=mode,pp=100*delta,relative_percent=100*delta/base))
        for model in ['route','fixed']:
            nums=[vals[model+x]*100 for x in ['','42','73']]
            runs.append(dict(**meta,model=model,der13=nums[0],der42=nums[1],der73=nums[2],mean=np.mean(nums),std=np.std(nums,ddof=1),variance=np.var(nums,ddof=1)))
        raw.extend(dict(**meta,**r) for r in read(path/'paired.csv'))
        if (path/'paired_ci.csv').exists():ci.extend(dict(**meta,**r) for r in read(path/'paired_ci.csv'))
        rows=read(path/'routing.csv')
        controls.append(dict(**meta,**{k:sum(float(r[k]) for r in rows) for k in list(rows[0])[2:]}))
    for path in sorted((root/'results').glob('paced_*.json')):
        data=json.load(path.open());data.pop('tests',None)
        pace.append(dict(test=path.stem,**data))
for f in sorted(out.glob('*_diagnosis.csv')):
    rows=read(f)
    for k in dict.fromkeys(r['group'] for r in rows):
        diagnosis.append(dict(dataset=rows[0]['dataset'],group=k,**{j:sum(int(r[j]) for r in rows if r['group']==k) for j in list(rows[0])[3:]}))
for name,rows in [('models',summary),('paired',raw),('intervals',ci),('seeds',runs),('realtime',pace),('routing',controls),('v13_failures',diagnosis)]:save(name,rows)
for r in summary:
    if r['model']!='route':continue
    print(r['version'],r['dataset'],*(round(100*float(r[k]),4) if r[k] else '-' for k in ['DER','Miss','FA','Ovl','Weak','Recovery','Net','SetDamage']),r['recovered'],r['fp'])
