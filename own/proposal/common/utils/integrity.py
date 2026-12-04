"""Inventory immutable inputs or verify the hashes in a prior inventory."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROOTS = ('llm-only','spatial-only','acoustic-only','evaluation','manifests','data','figures','reports')
SKIP = {'.venv','__pycache__','.pytest_cache','overnight'}

def files():
    for base in ROOTS:
        for dirname, dirs, names in os.walk(ROOT/base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP)
            for name in sorted(names):
                path = Path(dirname)/name
                if path.is_file():
                    yield path

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('inventory',type=Path)
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--also-verify',type=Path,action='append',default=[])
    cli.add_argument('--receipt',type=Path)
    args=cli.parse_args()
    if args.verify:
        checked={}
        inventories=[]
        for inventory in [args.inventory,*args.also_verify]:
            count=total=0
            with inventory.open() as f:
                for row in csv.DictReader(f):
                    path=ROOT/row['path']
                    st=path.stat()
                    key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
                    if key not in checked:
                        checked[key]=digest(path)
                    if st.st_size!=int(row['bytes']) or checked[key]!=row['sha256']:
                        raise ValueError(f'Input checksum or size changed: {path}')
                    count+=1
                    total+=st.st_size
            inventories.append(dict(inventory=inventory.name,verified_paths=count,bytes=total))
        if args.receipt:
            payload=dict(verified_at=datetime.datetime.now().astimezone().isoformat(),algorithm='SHA-256',
                         inventories=inventories,unique_files_read=len(checked),unique_bytes_read=sum(k[2] for k in checked))
            stage=args.receipt.with_suffix('.partial')
            stage.write_text(json.dumps(payload,indent=2)+'\n')
            stage.replace(args.receipt)
    else:
        stage=args.inventory.with_suffix('.partial')
        with stage.open('w') as f:
            w=csv.writer(f); w.writerow(['path','bytes','sha256'])
            for p in files():
                w.writerow([p.relative_to(ROOT),p.stat().st_size,digest(p)])
        stage.replace(args.inventory)
