"""Archive completed, freshly generated intermediate bytes and verify a lossless round trip."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument('files',type=Path,nargs='+')
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts/outputs').resolve()
for item in args.files:
    p=item.resolve(strict=True)
    if not p.is_relative_to(root) or item.is_symlink():
        raise ValueError(f'Expected a new-run intermediate: {item}')
    wav=p.suffix=='.wav' and p.parent.name.startswith('moss-aishell') and p.with_suffix('.json').is_file()
    wav=wav or (p.suffix=='.wav' and p.parent.name in ('ls-ami-main','ls-ami-dev') and (p.parent/'score.json').is_file() and p.with_suffix('.h5').is_file())
    tensor=p.name=='predictions.pt' and (p.parent/'score.json').is_file()
    if not (wav or tensor):raise ValueError(f'Completion evidence is missing for {p}')
    with p.open('rb') as f:expected=hashlib.file_digest(f,'sha256').hexdigest()
    out=p.with_suffix(p.suffix+'.zst')
    tmp=out.with_suffix('.zst.partial')
    if tmp.exists() or out.exists():raise FileExistsError(out)
    subprocess.run(['zstd','-q','-7','-T1',str(p),'-o',str(tmp)],check=True)
    with subprocess.Popen(['zstd','-qd','-c',str(tmp)],stdout=subprocess.PIPE) as restore:
        restored=hashlib.file_digest(restore.stdout,'sha256').hexdigest()
        assert restore.wait()==0
    if restored!=expected:raise RuntimeError(f'Roundtrip failed for {p}')
    tmp.rename(out)
    with out.open('rb') as f:packed=hashlib.file_digest(f,'sha256').hexdigest()
    manifest=out.with_suffix('.sha256.json')
    manifest.write_text(json.dumps(dict(original=p.name,original_bytes=p.stat().st_size,
        original_sha256=expected,compressed_bytes=out.stat().st_size,compressed_sha256=packed),indent=2)+'\n')
    p.unlink()
    print(p,out.stat().st_size,flush=True)
