from pathlib import Path
import sys
base=Path('v14')
if sys.argv[1]=='ac':
    import v12.acquire as a
    a.base=base
    a.main('ov30')
else:
    import v12.spatial as sp
    sp.base=base
    if len(sys.argv)>2:
        records=sp.records
        sp.records=lambda job:records(job)[int(sys.argv[2]):int(sys.argv[3])]
    sp.run('ov30',sys.argv[1])
