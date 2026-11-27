"""Prepare AliMeeting test references preserving the original TextGrid speaker names."""
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

root = (Path(__file__).resolve().parents[1]/'.artifacts').resolve()
revision = '5f1b1b33216d05afb121d629c58e418fc96e77bf'


@lru_cache(None)
def converter():
    repo = root/'src/plaquet-datasets-pyannote'
    for name in ('alimeeting/setup.sh','src/datasets_pyannote/rttm.py','src/datasets_pyannote/cli/variant_matching.py'):
        assert (repo/name).read_bytes()==subprocess.check_output(['git','-C',repo,'show',revision+':'+name])
    init, = (root/'env/data/lib').glob('python*/site-packages/textgrid/__init__.py')
    assert hashlib.sha256((init.parent/'textgrid.py').read_bytes()).hexdigest()=='672d67be5e774bf64a018133bcd3d004bbf581dd5464f925485ebb76218dd714'
    spec = importlib.util.spec_from_file_location('textgrid',init,submodule_search_locations=[str(init.parent)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules['textgrid'] = mod
    spec.loader.exec_module(mod)
    sys.path.insert(0,str(repo/'src'))
    from datasets_pyannote.rttm import textgrid_to_annotation
    return textgrid_to_annotation


@lru_cache(None)
def grids():
    data = root/'data/alimeeting'
    labels = json.loads((data/'annotations.json').read_bytes())
    assert labels['archive_sha256']==json.loads((data/'manifest.json').read_bytes())['archive_sha256']
    return {Path(r['file']).stem:r for r in labels['files'] if r['file'].startswith('TextGrid/far/')}


def write_reference(uid, path):
    original = uid.rsplit('_',1)[0]
    entry = grids()[original]
    grid = root/'data/alimeeting'/entry['file']
    assert hashlib.sha256(grid.read_bytes()).hexdigest()==entry['sha256']
    annotation = converter()(str(grid))
    assert annotation.uri==original
    annotation.uri = uid
    path.write_text(annotation.to_rttm())
