"""Generate FGNT filters for the four further rooms with signed ArrayDPS demonstration recordings."""
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl

from arraydps_sms_rooms import base,read,root,save,sha,source


def main():
    proof=read(base/'evidence/inputs/arraydps-sms-room-test.json')
    pilot=read(base/'evidence/inputs/arraydps-sms-author-render-0.json')
    assert pilot['source_commit']==proof['source_commit']
    demos=read(base/'evidence/inputs/arraydps-sms-author-ground-truth.json')
    ids=sorted({s.split('_')[0] for s in demos['examples']}-{'0'},key=int)
    assert len(ids)==4
    folder=root/'outputs/arraydps-sms-rooms/test'
    catalog=folder/'rooms/scenarios.json'
    assert sha(catalog)==proof['geometry_sha256']
    rooms=read(catalog)['datasets']['test_eval92']
    out=folder/'author-demo-rooms'
    out.mkdir(exist_ok=True)
    selected=out/'scenarios.json'
    expected={'datasets':{'test_eval92':{n:rooms[n] for n in ids}}}
    filters=[out/'test_eval92'/n/f'h_{i}.wav' for n in ids for i in range(4)]
    with (out/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if selected.exists(): assert read(selected)==expected
        else: save(selected,expected)
        receipt=out/'generation.json'
        if not receipt.exists():
            assert not any(p.exists() for p in filters), 'An interrupted attempt must be retained before restarting'
            command=[str(Path(sys.executable).with_name('mpiexec')),'-n','2',sys.executable,'-m',
                     'sms_wsj.database.create_rirs','rirs','with',f'database_path={out}']
            start=time.monotonic()
            subprocess.run(command,env=dict(os.environ,PYTHONPATH=str(source)),check=True)
            save(receipt,dict(source_commit=proof['source_commit'],scenario_sha256=sha(selected),command=command,
                              seconds=time.monotonic()-start,filters={str(p.relative_to(out)):sha(p) for p in filters}))
        result=read(receipt)
        assert result['filters']=={str(p.relative_to(out)):sha(p) for p in filters}
    print(ids,sha(receipt),flush=True)


if __name__=='__main__':
    main()
