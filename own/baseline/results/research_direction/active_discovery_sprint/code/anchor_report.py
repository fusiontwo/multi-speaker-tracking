"""Export the frozen 18-meeting overlay scorer; keep the prospectively hashed producer intact."""
import pandas as pd
from anchored import evaluate,frozen_slots
from common import OUT,read,digest,save
from scoring import refs

def main():
    source=OUT/'anchor_blind.csv.gz'
    assert digest(source)==read(OUT/'anchor_seal.json')['decisions']
    decisions=pd.read_csv(source,keep_default_na=False);out=[];events=[]
    for (sid,method),g in decisions.groupby(['session','policy']):
        # The outer CSV already has these two join keys. Pass only the decision payload to the frozen scorer.
        payload=g.drop(columns=['session','policy']).to_dict('records')
        metrics,detail=evaluate(sid,frozen_slots(sid,len(refs(sid)['owner'])),payload)
        key={'session':sid,'policy':method}
        out.append(key|metrics);events.extend(key|r for r in detail)
    pd.DataFrame(out).fillna(0).to_csv(OUT/'anchor_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'anchor_events.csv.gz',index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':main()
