"""Hash model files behind symlinked cache directories omitted by a non-following tree walk."""
import csv,hashlib,os
from pathlib import Path
root=Path(__file__).resolve().parents[2];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
out=root/'runs'/rid/'environment/model_cache_sha256.csv'
sources=[root/'acoustic-only/checkpoint',root/'llm-only/checkpoint',root/'evaluation/linguistic_proxy/checkpoint',root/'llm-only/comparison-30b/checkpoint',root.parent/'baseline/.artifacts/models/diarizen-v2',root.parent/'baseline/.artifacts/models/embedding']
sources.extend((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*'))
stage=out.with_suffix('.partial')
with stage.open('w') as f:
    w=csv.writer(f);w.writerow(['path','resolved','bytes','sha256'])
    for folder in sources:
        for path in sorted(folder.resolve().rglob('*')):
            if path.is_file():
                with path.open('rb') as src:sha=hashlib.file_digest(src,'sha256').hexdigest()
                w.writerow([folder/path.relative_to(folder.resolve()),path.resolve(),path.stat().st_size,sha])
stage.replace(out)
