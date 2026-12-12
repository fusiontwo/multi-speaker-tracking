import argparse,csv,json,os,subprocess,tempfile,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from common.data_adapters.audio_features import *
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');dst=Path(__file__).resolve().parents[1]/'results'/rid
cli=argparse.ArgumentParser();cli.add_argument('--protocol-c',action='store_true');args=cli.parse_args()
if args.protocol_c:dst=next((root/'experiments').glob('E01_*'))/'results'/rid/'protocol_C'
def rows(name):
    with (dst/name).open() as f:return list(csv.DictReader(f))
en=rows('enrollment_audio.csv');ev=rows('evaluation_audio.csv'); net=Voice()
xy=np.array([[.10*np.cos(k*np.pi/4),.10*np.sin(k*np.pi/4)] for k in range(8)]);array=Array(xy)
if args.protocol_c:array=notsofar()
recordings=json.loads((dst/'recordings.json').read_text());folder=dst/'audio_predictions';folder.mkdir(exist_ok=True)
for mid,source in recordings.items():
    output=folder/(mid+'.json')
    if output.exists():continue
    paths=source['paths']
    with tempfile.TemporaryDirectory(dir=root/'runs'/rid/'checkpoints') as tmp:
        if paths[0].endswith('.sph'):
            dest=Path(tmp)/'room.wav';decoder=root.parents[1]/'ICSI/tools/sph2pipe-2.5/sph2pipe'
            subprocess.run([str(decoder),'-f','wav',paths[0],str(dest)],check=True);paths=[dest]
        def values(r):
            x=load(paths,r['start_time'],r['end_time'])
            return net(x[:,0]),array(x) if source['array'] else None
        vectors={};angles={}
        for r in (r for r in en if r['meeting_id']==mid):
            v,s=values(r);vectors.setdefault(r['speaker'],[]).append(v)
            if s is not None:angles.setdefault(r['speaker'],[]).append(s)
        vprof={k:unit(np.mean(v,axis=0)) for k,v in vectors.items()};sprof={k:circular(v) for k,v in angles.items()}
        preds=[]
        for r in (r for r in ev if r['meeting_id']==mid):
            try:
                v,s=values(r);cos={k:float(c@v) for k,c in vprof.items()}
                ang={k:distance(c,s) for k,c in sprof.items()}
                preds.append(dict(meeting_id=mid,utterance_id=r['utterance_id'],Acoustic=max(cos,key=cos.get),Spatial=min(ang,key=ang.get) if ang else None,cosines=cos,angles=ang,doa=s,status='ok'))
            except (ValueError,RuntimeError,AssertionError) as e:preds.append(dict(meeting_id=mid,utterance_id=r['utterance_id'],Acoustic='',Spatial='' if sprof else None,status='error',error=str(e)))
        obj=dict(enrollment_angles=sprof,predictions=preds);stage=output.with_suffix('.partial');stage.write_text(json.dumps(obj));stage.replace(output)
    print(mid,len(preds),flush=True)
