"""Cross-check each test WAV and transcript against the original OpenSLR 123 corpus."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from verify_audio_archive import OrderedRanges

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
out=root/'data/diarization-benchmarks/ramc'
rows=json.loads((out/'manifest.json').read_text())
want={r['uid']+ext:r[key] for r in rows for ext,key in [('.wav','original_wav_sha256'),('.txt','original_txt_sha256')]}
size=15470673657
url='https://www.openslr.org/resources/123/MagicData-RAMC.tar.gz'
stream=OrderedRanges(url,size)
verified={}
with io.BufferedReader(stream,1<<20) as f:
    with tarfile.open(fileobj=f,mode='r|gz') as tar:
        for m in tar:
            name=Path(m.name).name
            if not m.isfile() or name not in want:continue
            actual=hashlib.file_digest(tar.extractfile(m),'sha256').hexdigest()
            if actual!=want[name]:raise ValueError(f'Test distribution differs from original {m.name}')
            assert name not in verified
            verified[name]=actual
            print(len(verified),name,flush=True)
    while f.read(1<<20):pass
stream.pool.shutdown()
assert set(verified)==set(want) and len(verified)==86
(out/'origin.json').write_text(json.dumps(dict(url=url,bytes=size,archive_sha256=stream.sha.hexdigest(),files=verified),indent=2)+'\n')
