"""Download pinned public weights, preserving a receipt after each asset."""
import argparse
import json
import shutil
import time
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    'css': dict(repo_id='microsoft/NOTSOFAR', repo_type='dataset',
                revision='ba8fd0f034ce185fe4d24f47e53b4b8194795f07',
                allow_patterns=['css-models/notsofar/conformer1.0/*']),
    'text': dict(repo_id='Qwen/Qwen2.5-3B-Instruct',
                 revision='aa8e72537993ba99e69dfaafa59ed015b17504d1'),
    'audio': dict(repo_id='Qwen/Qwen2-Audio-7B-Instruct',
                  revision='0a095220c30b7b31434169c3086508ef3ea5bf0a'),
}
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('assets', nargs='*', default=list(ASSETS))
    args = p.parse_args()
    for name in args.assets:
        if shutil.disk_usage(ROOT).free < 40 * 1024**3:
            raise RuntimeError('Less than 40 GiB free; preserve disk reserve.')
        cfg = ASSETS[name]
        start = time.time()
        print('Downloading', name, cfg['repo_id'], flush=True)
        path = snapshot_download(**cfg, local_dir=ROOT/'models'/name, max_workers=2)
        (ROOT/'models'/f'{name}.receipt.json').write_text(json.dumps(
            dict(**cfg, path=path, download_seconds=time.time()-start), indent=2))
        print('READY', name, flush=True)
