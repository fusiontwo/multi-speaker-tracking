"""Verify the pinned offline sources and record the inputs to both comparisons."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import ART, BASE, CKPT_SHA, CONFIG, DATA, EXTRA, MICS, OLD, SETS, TREE, digest

ARCHIVE = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
RELEASE = '9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'
DATA_REV = 'e644e8496c99e74b259bc01e1f098553ae0d0ef9'
AUTHOR = 'results/per_scene/pact_full/1_4ch_fixed.csv'
METRIC = 'delta_ITD_gccphat_mean'


def git(*args):
    return subprocess.check_output(['git', '-C', str(TREE), *args], env=dict(os.environ, GIT_NO_LAZY_FETCH='1'))


def author_blob(path):
    return git('show', ARCHIVE + ':' + path)


def export(subset, installation):
    config = 'spatex_variable'
    if MICS[subset] > 4:
        config += '_budget%d' % MICS[subset]
    return OLD / ('eval-' + installation) / 'per_scene/seg_2s' / subset / config / 'per_sample.csv'


def stream_hash(handle):
    sha = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b''):
        sha.update(chunk)
    return sha.hexdigest()


def verify_sources():
    import numpy
    import soundfile
    import torch
    assert torch.__version__ == '2.4.1+cpu'
    assert git('rev-parse', 'HEAD').decode().strip() == RELEASE
    assert not git('diff', 'HEAD', '--name-only', '--', 'src', 'pact', 'configs').strip()
    ds = json.loads((DATA / 'ds.json').read_bytes())
    assert ds['sha'] == DATA_REV
    tree = json.loads((DATA / 'tree.json').read_bytes())
    files = dict(reversed(line.split(maxsplit=1)) for line in (DATA / 'files.sha256').read_text().splitlines())
    archives = {}
    for subset in SETS:
        path = DATA / 'archives' / (subset + '.tar.gz')
        lfs = next(entry['lfs'] for entry in tree if entry['path'] == 'archives/' + path.name)
        with path.open('rb') as f:
            assert stream_hash(f) == lfs['oid'] and path.stat().st_size == lfs['size']
        wanted = {'data/seg_2s/%s/%s/%06d.%s' % (subset, kind, i, ext)
                  for i in range(500) for kind, ext in [('meta','json'), ('target','wav'), ('mixture','wav')]}
        with tarfile.open(path, 'r|gz') as tar:
            for member in tar:
                if member.name in wanted:
                    assert member.isfile()
                    assert stream_hash(tar.extractfile(member)) == files['./' + subset + '/' + member.name]
                    wanted.remove(member.name)
        assert not wanted, (subset, list(wanted)[:3])
        archives[subset] = dict(lfs_sha256=lfs['oid'], archive_bytes=lfs['size'], verified_scene_input_files=1500)
    assert set(git('ls-tree','--name-only',ARCHIVE+':results/per_scene/pact_full').decode().splitlines()) == {
        '1_4ch_fixed.csv','3_var_match.csv','4_var_unmatch.csv'}
    table1 = list(csv.DictReader(io.StringIO(author_blob('results/table1.csv').decode())))
    assert {r['subset'] for r in table1} == {'3_var_match','4_var_unmatch'}
    evidence = [CONFIG, EXTRA, TREE/'checkpoints/spatex_variable.pt', DATA/'files.sha256',
                DATA/'tree.json', ART/'docs/spatex.pdf', OLD/'logs/gpu.log',
                BASE/'evidence/inputs/spatex-paperfaithful-tolerance-20261202.json']
    for subset in SETS:
        evidence += [export(subset, run) for run in 'AB']
        evidence.append(ART/'outputs/spatex-ditd-20261202'/('cpu-fp32-pactinfer-%s.jsonl' % subset))
    hashes = {}
    for path in evidence:
        with path.open('rb') as f:
            key = ('artifact/' + str(path.relative_to(ART))) if ART in path.parents else str(path.relative_to(BASE))
            hashes[key] = stream_hash(f)
    assert hashes['artifact/src/spatex/checkpoints/spatex_variable.pt'] == CKPT_SHA
    return dict(release=RELEASE, author_archive=ARCHIVE, dataset=ds['id'], dataset_revision=DATA_REV,
                paper='arXiv:2611.03119v1', python=sys.version, torch=torch.__version__, numpy=numpy.__version__,
                soundfile=soundfile.__version__, libsndfile=soundfile.__libsndfile_version__, machine=platform.machine(),
                inference_sha256=digest((HERE/'score.py').read_bytes()), preregistration_sha256=digest((HERE/'PLAN.md').read_bytes()),
                author_blob_sha256={p:digest(author_blob(p)) for p in [AUTHOR, 'results/table1.csv','results/table3_pact.csv','results/SOURCES.json']},
                archives=archives, file_sha256=hashes)


if __name__ == '__main__':
    result = verify_sources()
    (HERE / 'provenance.json').write_text(json.dumps(result, indent=2) + '\n')
