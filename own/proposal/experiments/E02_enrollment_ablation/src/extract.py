import json,os,sys,sqlite3
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from common.data_adapters.audio_features import *
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
req=json.loads((dst/'blind_reference_requests.json').read_text())
db=sqlite3.connect(dst/'reference_features.sqlite');db.execute('create table if not exists features (id text primary key,doa real, voice blob)')
net=Voice();array=notsofar()
for i,(uid,r) in enumerate(req.items()):
    if db.execute('select 1 from features where id=?',(uid,)).fetchone():continue
    x=load([root/'data'/p for p in r['channels']],r['start_time'],r['end_time'])
    # Reflection-padded filter bank requires > 200 samples. Pad only the observed tail with zeros.
    if len(x)<1024:x=np.pad(x,((0,1024-len(x)),(0,0)))
    v=net(x[:,0]);doa=array(x)
    db.execute('insert into features values(?,?,?)',(uid,doa,v.astype('float32').tobytes()))
    if i%25==0:db.commit()
db.commit();print('features',db.execute('select count(*) from features').fetchone(),flush=True)
