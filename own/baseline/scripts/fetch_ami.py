"""Fetch official AMI test recordings using the upstream split."""
import argparse, concurrent.futures, hashlib, json, subprocess, wave
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('store',type=Path)
args=p.parse_args()
root=args.store.resolve()
sessions=(root/'upstream/ami-setup/lists/test.meetings.txt').read_text().split()
def fetch(pair):
    s,mic=pair
    name=s+'.'+mic+'.wav'
    dest=root/'assets/ami'/mic/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    url=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{s}/audio/{name}'
    if not dest.exists():
        tmp=dest.with_suffix('.download')
        subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','2','--max-time','240',url,'-o',str(tmp)],check=True)
        with wave.open(str(tmp)) as w:
            if w.getframerate()!=16000 or w.getnchannels()!=1 or w.getnframes()<16000: raise ValueError(name)
        tmp.rename(dest)
    with dest.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(session=s,mic=mic,url=url,bytes=dest.stat().st_size,sha256=sha)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    rows=list(pool.map(fetch,[(s,m) for m in ['Array1-01','Mix-Headset'] for s in sessions]))
(root/'evidence/ami-files.json').write_text(json.dumps(rows,indent=2)+'\n')
