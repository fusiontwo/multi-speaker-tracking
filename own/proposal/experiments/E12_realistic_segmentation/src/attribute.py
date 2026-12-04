"""Same detected intervals for spatial and acoustic inference; blind waveform paths only."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from common.data_adapters.audio_features import *
p=argparse.ArgumentParser();p.add_argument('methods',nargs='+');p.add_argument('--capture-scores',action='store_true');args=p.parse_args()
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
v=json.loads((ROOT/'acoustic-only/results/enrollment.json').read_text());s=json.loads((ROOT/'spatial-only/results/enrollment.json').read_text())
net=Voice();array=notsofar()
for method in args.methods:
    folder=dst/(method+'_predictions');folder.mkdir(exist_ok=True)
    for rec in json.loads((dst/'recordings.json').read_text()):
        mid=rec['meeting_id'];target=folder/(mid+'.json');src=dst/method/(mid+'.json')
        scorefile=dst/(method+'_candidate_scores')/(mid+'.json')
        capture=args.capture_scores or method=='diarizen'
        if not src.exists() or (target.exists() and (not capture or scorefile.exists())):continue
        centers={a:unit(np.array(q['centroid'],np.float32)) for a,q in v[mid].items()}; dirs={a:q['representative_deg'] for a,q in s[mid].items()}
        spans=json.loads(src.read_text());preds=[];scores=[]
        for segment in spans:
            row=dict(segment)
            try:
                x=load(rec['channels'],segment['a'],segment['b'])
                if len(x)<1024:x=np.pad(x,((0,1024-len(x)),(0,0)))
                vec=net(x[:,0]);theta=array(x)
                cos={k:float(vec@c) for k,c in centers.items()}
                angles={k:float(distance(theta,d)) for k,d in dirs.items()}
                row.update(Acoustic=max(cos,key=cos.get),Spatial=min(angles,key=angles.get),status='ok')
                if capture:scores.append(dict(a=row['a'],b=row['b'],cosine=cos,angular_distance=angles))
            except (ValueError,RuntimeError,AssertionError) as e:row.update(Acoustic='',Spatial='',status='error',error=str(e))
            if capture and row['status']!='ok':scores.append(dict(a=row['a'],b=row['b'],cosine={},angular_distance={}))
            preds.append(row)
        if target.exists():
            old=json.loads(target.read_text())
            assert [(r['a'],r['b'],r['Acoustic'],r['Spatial'],r['status']) for r in old]==[(r['a'],r['b'],r['Acoustic'],r['Spatial'],r['status']) for r in preds]
        else:
            stage=target.with_suffix('.partial');stage.write_text(json.dumps(preds));stage.replace(target)
        if capture:
            scorefile.parent.mkdir(exist_ok=True)
            stage=scorefile.with_suffix('.partial');stage.write_text(json.dumps(scores));stage.replace(scorefile)
        print(method,mid,len(preds),flush=True)
