from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent.parent
ROOT=HERE.parents[2]
RID='20261203T233924KST'
for p in (ROOT,ROOT/'common/evaluation',ROOT/'evaluation'):
    sys.path.insert(0,str(p))
OLD=HERE.parent/RID
DATA=HERE/'source_data'
RES=HERE/'results'
SEED=20261204
KEY=['meeting_id','utterance_id']
def src(i): return next((ROOT/'experiments').glob(f'E{i:02d}_*'))/'results'/RID
def readj(path): return json.loads(path.read_text())
def writej(path,value):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n');tmp.replace(path)
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def rankkey(*args):return digest('|'.join(map(str,(SEED,*args))))
