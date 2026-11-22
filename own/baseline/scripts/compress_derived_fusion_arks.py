"""Losslessly archive only this task's completed, newly generated Kaldi caches."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from evaluation.io import digest

ROOT=Path('results/metrics/nsd_channel_fusion_diagnostic')
RECEIPT=ROOT/'lossless_ark_archive.json'


def main():
    p=argparse.ArgumentParser();p.add_argument('--restore',action='store_true');a=p.parse_args()
    if a.restore:
        for row in json.loads(RECEIPT.read_text())['files']:
            target=Path(row['original']);archive=Path(row['archive'])
            assert target.resolve().is_relative_to(ROOT.resolve())
            if target.exists():
                assert digest(target)==row['original_sha256'];continue
            assert digest(archive)==row['archive_sha256']
            with gzip.open(archive,'rb') as source,target.open('xb') as sink:
                shutil.copyfileobj(source,sink,4*1024*1024)
            assert digest(target)==row['original_sha256']
        print('Restored original derived bytes; compressed archives retained.');return
    if RECEIPT.exists():raise FileExistsError(RECEIPT)
    done=json.loads(Path('results/logs/nsd_channel_fusion_frontends_receipt.json').read_text())
    assert done['status']=='completed' and done['returncode']==0
    rows=[]
    for path in sorted(ROOT.glob('channel*/frontend/*.ark')):
        if path.stat().st_size<1024*1024:continue
        sha=digest(path);size=path.stat().st_size;archive=path.with_suffix('.ark.gz')
        with path.open('rb') as source,archive.open('xb') as compressed:
            with gzip.GzipFile(filename='',mode='wb',compresslevel=6,fileobj=compressed,mtime=0) as sink:
                shutil.copyfileobj(source,sink,4*1024*1024)
        restored=hashlib.sha256()
        with gzip.open(archive,'rb') as source:
            while part:=source.read(4*1024*1024):restored.update(part)
        if restored.hexdigest()!=sha:raise RuntimeError('Lossless roundtrip failed')
        rows.append(dict(original=str(path),archive=str(archive),original_bytes=size,archive_bytes=archive.stat().st_size,
            original_sha256=sha,archive_sha256=digest(archive),decompressed_sha256=restored.hexdigest()))
        # Commit the verified reconstruction record before removing this derived copy.
        RECEIPT.write_text(json.dumps(dict(files=rows,scope='Only newly generated fusion diagnostic .ark intermediates; all original datasets untouched',
            restore_command='.venv/bin/python -m scripts.compress_derived_fusion_arks --restore'),indent=2)+'\n')
        path.unlink()
    print(json.dumps(dict(files=len(rows),original_bytes=sum(r['original_bytes'] for r in rows),archive_bytes=sum(r['archive_bytes'] for r in rows))),flush=True)


if __name__=='__main__':main()
