from pathlib import Path
import hashlib
import json
import shutil
import urllib.parse
import urllib.request

root = Path(__file__).resolve().parents[3]
target = root/'.artifacts/outputs/community-published-msdwild-20261203/sources'
tree = json.loads((root/'audit/reaudit-community/hf_tree_calibration.json').read_bytes())
revision = 'f16484dff77dfee6ded6897880dfc9c786b1b49c'
for obj in tree:
    path = obj['path']
    if 'msdwild' not in path.lower() and path != 'pretrained@epoch109.ckpt':
        continue
    output = target/Path(path).name
    if not output.exists():
        url = 'https://huggingface.co/aplaquet/IS2024-powerset-calibration/resolve/'+revision+'/'+urllib.parse.quote(path)
        temp = output.with_suffix('.pending')
        with urllib.request.urlopen(url, timeout=90) as source, temp.open('wb') as out:
            shutil.copyfileobj(source, out, 1024*1024)
    else:
        temp = output
    assert temp.stat().st_size == obj['size']
    if 'lfs' in obj:
        with temp.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == obj['lfs']['oid']
    else:
        raw = temp.read_bytes()
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest() == obj['oid']
    temp.replace(output)
    print(output.name, obj['size'], flush=True)
