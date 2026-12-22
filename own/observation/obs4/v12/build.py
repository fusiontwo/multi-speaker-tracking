"""Run per-recording extraction only when both atomic caches have committed."""
import time,sys
import v12.spatial as sp
records=sp.records
todos=[(job,r) for job in sys.argv[1:] for r in records(job)]
while todos:
 left=[]
 for job,r in todos:
  if any(not (sp.base/'cache'/(r['id']+k+'.npz')).exists() for k in ['_pc','_ac']):
   left.append((job,r))
   continue
  sp.records=lambda _:[r]
  sp.run(job,'features')
 todos=left
 if todos:time.sleep(5)
