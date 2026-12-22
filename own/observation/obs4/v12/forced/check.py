"""Annotation sensitivity and lag diagnostics only. Do not adjust clocks or model outputs."""
from build import files,load,root,Path,mapping
from scipy.signal import correlate
import math,csv,json
import numpy as np
import soundfile as sf
speaker=load(mapping)['spk_map']['notsofar1']
def lag(a,b,radius=200):
    # Positive lag means A comes later than B. Search only for an audit statistic.
    aa=np.asarray(a,dtype='f8');bb=np.asarray(b,dtype='f8')
    aa=aa-aa.mean(axis=0);bb=bb-bb.mean(axis=0)
    mid=len(aa)-1
    score=sum(correlate(x,y,method='fft')[mid-radius:mid+radius+1] for x,y in zip(aa.T,bb.T))
    return int(np.argmax(score)-radius)
def mark(y,col,lo,hi):
    y[max(0,math.ceil(lo*100-.5)):math.ceil(hi*100-.5),col]=True
def channel_check(paths,n):
    peak=[]
    for part in (.2,.5,.8):
        bank=np.stack([sf.read(p,start=round(n*part),frames=16000,dtype='float32')[0] for p in paths])
        for x in bank[1:]:
            z=correlate(x,bank[0],method='fft')
            peak.append(int(np.argmax(abs(z[15999-80:15999+81]))-80))
    return peak
meta=iter(load(root/'coverage.json'))
out=[]
for split,path in files.items():
    for old,new in zip(load(path),load(root/(split+'.json'))):
        c=next(meta);assert c['id']==old['id']==new['id']
        frames=c['frames'];n=(frames+159)//160
        ids=old['spk']
        codes=['notsofar1_'+speaker[i] for i in ids]
        seg=np.zeros((n,len(ids)),bool);word=np.zeros_like(seg)
        turns=load(Path(old['annot']))
        for t in turns:
            i=ids.index(t['speaker_id'])
            mark(seg,i,t['start_time'],t['end_time'])
            for _,a,b in t.get('word_timing') or []:mark(word,i,a,b)
        masks={'segment':seg,'word':word}
        r=dict(split=split,id=c['id'],source=c['source'],frames=n,turns=len(turns),untimed=sum(not t.get('word_timing') for t in turns))
        if c['source']=='FastMSS_MC':
            forced=np.zeros_like(seg)
            for line in Path(new['annot']).read_text().splitlines():
                t=line.split()
                a=float(t[3]);mark(forced,codes.index(t[7]),a,a+float(t[4]))
            masks['forced']=forced
        for name,x in masks.items():
            r[name+'_spk']=int(x.sum())
            r[name+'_overlap']=int((x.sum(1)>=2).sum())
            if split=='holdout':
                if name=='segment':
                    audio=sf.read(old['paths'][0],dtype='float32')[0]
                    power=np.log(1e-10+(np.pad(audio,(0,n*160-len(audio))).reshape(n,160)**2).mean(1))
                    r['peak_lag_samples']=channel_check(old['paths'],frames)
                r[name+'_energy_lag_ms']=10*lag(power[:,None],x.any(1)[:,None])
            if name=='segment':continue
            for target in ['segment','word'] if name=='forced' else ['segment']:
                key=name+'_vs_'+target
                y=masks[target]
                r[key+'_lag_ms']=10*lag(x,y)
                r[key+'_diff']=int((x^y).sum())
                r[key+'_intersection']=int((x&y).sum())
                r[key+'_union']=int((x|y).sum())
        out.append(r)
with (root/'label_check.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in out for k in row)))
    w.writeheader();w.writerows(out)
summary={}
for split in files:
    for cohort in ('all','forced_available'):
        rows=[row for row in out if row['split']==split and (cohort=='all' or row['source']=='FastMSS_MC')]
        key=split+'_'+cohort
        d=summary[key]=dict(records=len(rows))
        for k in rows[0]:
            if any(k not in row for row in rows):continue
            if k.endswith('_lag_ms'):
                v=[row[k] for row in rows];d[k]=dict(median=float(np.median(v)),min=min(v),max=max(v))
            elif k=='peak_lag_samples':
                vals=[abs(v) for row in rows for v in row[k]]
                d[k]=dict(count=len(vals),median=float(np.median(vals)),max=max(vals))
            elif isinstance(rows[0][k],int): d[k]=sum(row[k] for row in rows)
        for k,v in list(d.items()):
            if k.endswith('_union'):d[k[:-5]+'iou']=d[k[:-5]+'intersection']/v
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for k in summary:
    if k.endswith('available'):print(k,summary[k])
