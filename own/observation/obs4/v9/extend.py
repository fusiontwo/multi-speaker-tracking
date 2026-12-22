from v9.freeze import base,sha,lock
import json
rows=json.load(open(base/'configs/train.json'))[8:]
for r in rows:r.update(start=(r['frames']//7680-32)*3840,blocks=64)
p=base/'configs/grow.json'
lock(p,json.dumps(rows,indent=2));lock(base/'configs/grow.sha256',f'{sha(p)}  {p}\n')
