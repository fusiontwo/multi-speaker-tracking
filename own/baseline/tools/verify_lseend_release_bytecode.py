"""Compare evaluation routines in the authors' CPython 3.9 artifacts with the pinned official sources."""
import dis
import hashlib
import importlib.util
import json
import marshal
from pathlib import Path
import subprocess
import sys
import types

base = Path(__file__).resolve().parents[1]
repo = (base / '.artifacts/src/lseend').resolve()
release = 'abb1e530f43ab34749455dfc98c0a4694f508095'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def routines(node, prefix=''):
    for child in node.co_consts:
        if isinstance(child, types.CodeType):
            name = prefix + child.co_name
            yield name, child
            yield from routines(child, name + '.')


def normalized(node):
    if isinstance(node, types.CodeType):
        return dict(code=node.co_code.hex(), names=node.co_names, args=[node.co_argcount,
                    node.co_posonlyargcount, node.co_kwonlyargcount, node.co_flags], vars=node.co_varnames,
                    free=node.co_freevars, cell=node.co_cellvars, constants=[normalized(v) for v in node.co_consts])
    if isinstance(node, (tuple, frozenset)):
        entries = [normalized(v) for v in node]
        return [type(node).__name__, sorted(entries, key=repr) if isinstance(node, frozenset) else entries]
    return [type(node).__name__, repr(node)]


def fingerprint(node):
    return sha(json.dumps(normalized(node), sort_keys=True).encode()) if node else None


def git_bytes(revision, path):
    return subprocess.check_output(['git','-C',str(repo),'show',revision+':LS-EEND/'+str(path)])


def main():
    assert sys.version_info[:2] == (3, 9)
    revision = json.loads((base / 'locks/sources.json').read_bytes())['lseend']['commit']
    files = {'datasets/feature': ['stft','transform','get_labeledSTFT','get_frame_labels','splice','subsample'],
             'datasets/kaldi_data': ['load_wav','KaldiData.load_wav','load_segments','KaldiData.__init__'],
             'datasets/diarization_dataset': ['KaldiDiarizationDataset.__getfulllabel__','KaldiDiarizationDataset.__init__'],
             'datasets/diarization_dataset_on_the_fly': ['KaldiDiarizationDataset.__getitem__','KaldiDiarizationDataset.__init__'],
             'train/oln_tfm_enc_dec_spk_pit_on_the_fly': ['SpeakerDiarization.test_step']}
    results = []
    for stem, selected in files.items():
        name = Path(stem)
        pyc = name.parent / '__pycache__' / (name.name+'.cpython-39.pyc')
        raw = git_bytes(release, pyc)
        assert raw[:4] == importlib.util.MAGIC_NUMBER and git_bytes(revision, pyc) == raw
        sources = [git_bytes(r, name.with_suffix('.py')) for r in (release, revision)]
        decoded = marshal.loads(raw[16:])
        versions = [dict(routines(c)) for c in [decoded, *(compile(s, str(name), 'exec') for s in sources)]]
        comparison = {}
        for fn in selected:
            functions = [v[fn] for v in versions]
            digests = [fingerprint(f) for f in functions]
            entry = dict(compiled_release=digests[0], release_source=digests[1], pinned_source=digests[2])
            if len(set(digests)) > 1:
                entry['installed_names'] = [list(f.co_names) for f in functions]
                entry['instructions_per_version'] = [len(list(dis.get_instructions(f))) for f in functions]
            comparison[fn] = entry
        results.append(dict(path=str(name), bytecode_sha256=sha(raw), source_sha256=[sha(s) for s in sources],
                            functions=comparison))
    report = dict(first_release=release, pinned_revision=revision, python=sys.version, modules=results,
                  scope='Compilation compared without importing bytecode. This checks functions, constants and instructions, excluding source locations. It cannot identify the external 8 kHz waveform conversion.')
    dest = base / 'evidence/inputs/lseend-official-compiled-evaluation.json'
    tmp = dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(dest)
    for row in results:
        print(row['path'],[(k,v['compiled_release']==v['pinned_source']) for k,v in row['functions'].items()])


if __name__ == '__main__':
    main()
