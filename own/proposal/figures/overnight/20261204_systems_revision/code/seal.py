"""Verify frozen input hashes and final output coverage; seal stable artifacts for this run."""
from shared import *
import subprocess
def run():
    run_dir=ROOT/'runs'/RID
    subprocess.run([sys.executable,str(ROOT/'common/utils/integrity.py'),str(run_dir/'environment/original_sha256.csv'),'--verify','--also-verify',str(run_dir/'environment/model_cache_sha256.csv'),'--also-verify',str(run_dir/'artifact_sha256.csv'),'--receipt',str(RES/'source_integrity.json')],check=True)
    inventory=HERE/'SHA256SUMS';inventory.touch(exist_ok=True)
    subprocess.run([sys.executable,str(HERE/'code/verify.py')],check=True)
    rows=[]
    for p in sorted(HERE.rglob('*')):
        if not p.is_file() or p==inventory or '__pycache__' in p.parts or p.suffix in ('.partial','.lock') or p.name.endswith(('-wal','-shm')):continue
        with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        rows.append(f'{h}  {p.relative_to(HERE)}')
    stage=inventory.with_suffix('.partial');stage.write_text('\n'.join(rows)+'\n');stage.replace(inventory)
if __name__=='__main__':run()
