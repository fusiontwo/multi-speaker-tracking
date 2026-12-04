import json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from common.data_adapters.wolf import classify,read_rows,Voice
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid/'wolf_twelve'
flow=read_rows(dst/'coverage.csv');model=None
for r in flow:
    folder=dst/r['game'];queries=read_rows(folder/'evaluation_blind.csv')
    if not queries or (folder/'predictions.csv').exists():continue
    if model is None:model=Voice()
    classify(r['game'],read_rows(folder/'enrollment.csv'),queries,folder/'predictions.csv',model)
p=dst/'inference_ready.json';t=p.with_suffix('.partial');t.write_text(json.dumps(dict(games=len(flow),targets=sum(int(r['selected']) for r in flow)))+'\n');t.replace(p)
