"""Score WOLF's independently segmented minute on distant microphones only."""
import json, os, sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from common.data_adapters.wolf import classify, read_rows, Voice

rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid/'wolf_manual'
if not json.loads((dst/'clock.json').read_text())['alignment_supported']:
    raise SystemExit('Headset clock could not be verified.')
ref=read_rows(dst/'enrollment.csv')
target=read_rows(dst/'evaluation_blind.csv')
assert len(ref)==24
classify('wolf_6',ref,target,dst/'predictions.csv',Voice())
