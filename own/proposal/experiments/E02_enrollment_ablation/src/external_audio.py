"""Read each unique held-out waveform once and cache a blind voice/DOA representation."""
import csv,json,os,sqlite3,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from common.data_adapters.audio_features import *
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');base=Path(__file__).resolve().parents[1]/'results'/rid/'external'
recordings=json.loads((next((root/'experiments').glob('E08_*'))/'results'/rid/'recordings.json').read_text())
with (base/'blind_audio.csv').open() as f: rows=list(csv.DictReader(f))
db=sqlite3.connect(base/'features.sqlite')
db.execute('create table if not exists features(meeting text,id text,voice blob,angle real,status text,primary key(meeting,id))')
net=Voice();array=Array(np.array([[.1*np.cos(k*np.pi/4),.1*np.sin(k*np.pi/4)] for k in range(8)]))
for mid in sorted({r['meeting_id'] for r in rows}):
    done={q[0] for q in db.execute('select id from features where meeting=?',(mid,))}
    pending=[r for r in rows if r['meeting_id']==mid and r['utterance_id'] not in done]
    if not pending:continue
    source=recordings[mid];files=source['paths']
    with tempfile.TemporaryDirectory(dir=root/'runs'/rid/'checkpoints') as tmp:
        if files[0].endswith('.sph'):
            wav=Path(tmp)/'room.wav';subprocess.run([str(root.parents[1]/'ICSI/tools/sph2pipe-2.5/sph2pipe'),'-f','wav',files[0],str(wav)],check=True);files=[wav]
        for r in pending:
            try:
                x=load(files,r['start_time'],r['end_time'])
                if len(x)<1024:x=np.pad(x,((0,1024-len(x)),(0,0)))
                voice=net(x[:,0]).astype('float32').tobytes();angle=float(array(x)) if source['array'] else None;status='ok'
            except (ValueError,RuntimeError,AssertionError) as exc:voice=angle=None;status=type(exc).__name__
            db.execute('insert into features values(?,?,?,?,?)',(mid,r['utterance_id'],voice,angle,status));db.commit()
    print(mid,len(pending),flush=True)
