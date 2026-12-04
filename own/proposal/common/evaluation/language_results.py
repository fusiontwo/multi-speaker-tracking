"""Read a transactional snapshot of a cross-study local inference journal."""
import json,sqlite3
import pandas as pd
from study import RUN
def predictions(i,model='30b'):
    path=RUN/'checkpoints'/('batch_'+model+'.sqlite')
    columns=['condition','meeting_id','utterance_id','prediction','status','tokens','source','prompt_hash']
    if not path.exists():return pd.DataFrame(columns=columns)
    db=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)
    try:
        rec=[dict(condition=c,meeting_id=m,utterance_id=u,prompt_hash=h,**json.loads(v)) for c,m,u,h,v in db.execute('select condition,meeting,utterance,hash,record from jobs join prompts using(hash) where experiment=?',(i,))]
    finally:db.close()
    return pd.DataFrame(rec,columns=None if rec else columns)
