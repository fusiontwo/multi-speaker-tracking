"""Supply one exact RIFF at a time to the frozen PhaseCoder test protocol."""
import json
from pathlib import Path
from unittest.mock import patch
from evaluation.io import digest
from experiments import rsl_test_localization as native
from scripts.rsl_lossless_cache import reconstruct

run_one=native.evaluate


def evaluate(row,model,coords):
    path=Path('data_external/rsl2019')/row['path']
    if (native.ROOT/path.stem/'complete.json').is_file() or path.is_file():
        return run_one(row,model,coords)
    meta=json.loads(path.with_suffix('.riff.json').read_text())
    if meta['original_sha256']!=row['sha256']:
        raise ValueError('Wrong RIFF source')
    blob=reconstruct(meta,path.with_suffix('.flac'))
    tmp=path.with_suffix('.restoring');tmp.write_bytes(blob);tmp.replace(path)
    try:
        return run_one(row,model,coords)
    finally:
        if digest(path)==row['sha256']:
            path.unlink()


if __name__=='__main__':
    with patch.object(native,'evaluate',evaluate):
        native.main()
