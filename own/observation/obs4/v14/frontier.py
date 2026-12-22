"""OFFLINE diagnostic only. Interpolate rates at a common count-FA, never export a decision rule."""
from v14.score import references,ordered,mapped,identity,write,np,Path
import csv
out=Path('results/figure_data/obs4_risk')
data=Path('v14/results')
def point(y,h,b,ab):
    m=y.sum(1);n=h.sum(1)
    new=(mapped(y,h&~b,ab)&y).sum()
    return np.array([y.sum(),(n-m).clip(0).sum(),(np.maximum(m,n)-(y&mapped(y,h,identity(y,h))).sum(1)).sum(),(y&~mapped(y,b,ab)).sum(),new,(h&~b).sum()-new])
def metrics(z):
    ref,fa,e,miss,rec,fp=z
    return dict(DER=e/ref,FA=fa/ref,Recovery=rec/miss,Net=(rec-fp)/ref)
rows=[]
for r,mask,y in references('ov30'):
    with np.load(Path('v14/cache')/(r['id']+'_ac.npz')) as f:p=f['p'][:len(mask)][mask]
    b=p>=.5;ab=identity(y,b)
    with np.load(data/(r['id']+'.npz')) as f:v=ordered(np.unpackbits(f['hyp_route'],axis=2).astype(bool),mask)
    rows.append(np.array([point(y,v,b,ab)]+[point(y,p>=(j/200),b,ab) for j in range(100,69,-1)]))
s=np.array(rows).sum(0);j=np.flatnonzero(s[1:,1]>=s[0,1])[0]
assert j>=1
mix=(s[0,1]-s[j,1])/(s[j+1,1]-s[j,1])
result=[dict(model='V14',**metrics(s[0])),dict(model='native_interpolated_offline_only',**metrics((1-mix)*s[j]+mix*s[j+1]))]
write(out/'ov30_fa_diagnostic.csv',result)
write(out/'ov30_native_curve.csv',[dict(native=t/200,**metrics(x)) for t,x in zip(range(100,69,-1),s[1:])])
print(result)
fusion=list(csv.DictReader(open(data/'fusion.csv')))
m=[]
for name in sorted(set(r['model'] for r in fusion)):
    counts={k:sum(int(r[k]) for r in fusion if r['model']==name) for k in list(fusion[0])[2:]}
    assert counts['ref']==s[0,0]
    m.append(dict(model=name,**counts,DER=counts['err']/counts['ref'],FA=counts['fa']/counts['ref'],Net=counts['net']/counts['ref'],Recovery=counts['recovered']/s[0,3]))
write(out/'ov30_fusion.csv',m)
