"""Reconstruct the NOTSOFAR word denominator from both releases and both saved reference manifests."""
from collections import Counter
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIX = ROOT / '.artifacts/src/dixtral'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_verified(path, digest):
    data = path.read_bytes()
    assert sha(data) == digest, path
    return data


def normalizer(name, tree, git_tree, commit):
    folder = tree / 'src/txt_norm'
    source = {}
    for f in ('english.py', 'basic.py', 'english.json', 'pre_english.json', '__init__.py'):
        data = (folder / f).read_bytes()
        assert data == subprocess.check_output(['git', '-C', str(git_tree), 'show', f'{commit}:src/txt_norm/{f}'])
        source[f] = sha(data)
    assert "return EnglishTextNormalizerNSF()" in (folder / '__init__.py').read_text()
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(folder)]
    sys.modules[name] = pkg
    return importlib.import_module(name + '.english').EnglishTextNormalizer(), source


def main():
    a = json.loads((HERE / 'recovery/verified/nsf-oracle-a.json').read_bytes())
    base = Path(a['receipt']).parent
    read_verified(Path(a['receipt']), a['receipt_sha256'])
    d_commit = '5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453'
    native = Path(a['identity']['tree'])
    native_norm, a_src = normalizer('dicow_nsf', native, ROOT/'.artifacts/src/ts-asr', a['identity']['commit'])
    dix_norm, b_src = normalizer('dixtral_nsf', DIX, DIX, d_commit)
    branch = '        if s.startswith("#ignore"):\n            return ""\n'
    a_code = (native/'src/txt_norm/english.py').read_text()
    b_code = (DIX/'src/txt_norm/english.py').read_text()
    assert b_code.count(branch) == 1 and b_code.replace(branch, '') == a_code
    assert all(a_src[f] == b_src[f] for f in ('basic.py','english.json','pre_english.json'))
    controls = {}
    for s in ['a little later', '#ignore="SegmTooShort" but', '#ignore="SegmTooShort"',"he's",'gone',"he's gone"]:
        controls[s] = [native_norm(s), dix_norm(s)]
    assert controls['a little later'] == ['a little later'] * 2
    assert controls['#ignore="SegmTooShort" but'] == ['ignore segmtooshort but','']
    assert controls["he's gone"][0] != controls["he's"][0] + ' ' + controls['gone'][0]
    ledger = ROOT / 'audit/dixtral-meeting-followup/asr-meetings.jsonl'
    archive = json.loads((HERE.parent/'dixtral/assembly.json').read_bytes())
    records = {}
    for line in read_verified(ledger, archive['ledger_sha256']).splitlines():
        meeting = json.loads(line)
        if meeting['dataset'] == 'nsf':
            for rec in meeting['cuts']:
                assert rec['recording'] not in records
                records[rec['recording']] = rec
    manifest = Path(a['identity']['inputs']['manifest'])
    read_verified(manifest, a['identity']['inputs']['manifest_sha256'])
    ref_folder, = (base/'exp').glob('*/test*/0/wer')
    a_cfg, = base.glob('outputs/*/*/.hydra/config.yaml')
    assert '  eval_text_norm: whisper_nsf' in a_cfg.read_text().splitlines()
    per_record = {}
    changed = []
    runtimes = {}
    totals = Counter()
    with gzip.open(manifest, 'rt') as f:
        for line in f:
            cut = json.loads(line)
            uid = cut['recording']['id']
            rec = records[uid]
            d_folder = ROOT / rec['scored_files']
            attempt = d_folder.parents[4]
            run_id = str(attempt.relative_to(ROOT))
            run_hashes = archive['runtimes'][run_id]
            dx_run = json.loads(read_verified(attempt/'runtime.json', run_hashes['runtime_sha256']))
            assert dx_run['code'] == d_commit and not dx_run['source_modified']
            cfg = (attempt/'hydra/.hydra/config.yaml').read_bytes()
            assert b'  eval_text_norm: whisper_nsf' in cfg.splitlines()
            runtimes[run_id] = dict(**run_hashes, config_sha256=sha(cfg))
            dx_manifest = read_verified(attempt/'reference.jsonl.gz', run_hashes['cut_manifest_sha256'])
            dx_cut, = (v for ln in gzip.decompress(dx_manifest).splitlines() if (v:=json.loads(ln))['id'] == rec['cut'])
            assert cut['id'] == rec['cut'] and cut['supervisions'] == dx_cut['supervisions']
            a_ref = read_verified(ref_folder/uid/'ref.json', a['per_session'][uid]['ref_sha256'])
            d_ref = read_verified(d_folder/'ref.json', rec['ref_sha256'])
            c = Counter()
            for sup, dx_sup, left, right in zip(cut['supervisions'], dx_cut['supervisions'], json.loads(a_ref), json.loads(d_ref), strict=True):
                assert {k:v for k,v in left.items() if k != 'words'} == {k:v for k,v in right.items() if k != 'words'}
                assert (left['session_id'],left['speaker']) == (uid,sup['speaker'])
                assert (native_norm(sup['text']),dix_norm(dx_sup['text'])) == (left['words'],right['words'])
                c.update(rows=1, native_words=len(left['words'].split()), dixtral_words=len(right['words'].split()))
                if left['words'] != right['words']:
                    assert (native_norm(dx_sup['text']),dix_norm(sup['text'])) == (left['words'],right['words'])
                    assert sup['text'].startswith('#ignore') and right['words'] == ''
                    changed.append(dict(recording=uid, source_id=sup['id'], source=sup['text'], native=left['words'], dixtral=right['words']))
                    c['changed'] += 1
            assert c['native_words'] == a['per_session'][uid]['length']
            assert uid not in per_record
            per_record[uid] = dict(runtime=run_id, native_ref_sha256=sha(a_ref), dixtral_ref_sha256=sha(d_ref), **c)
            totals.update(c)
            totals['identical_reference_files'] += a_ref == d_ref
    assert set(per_record) == set(records) == set(a['per_session']) and len(per_record) == 160
    assert (totals['rows'],totals['native_words'],totals['dixtral_words'],totals['changed']) == (38662,235740,235726,6)
    report = dict(hypothesis='H-NSF-CROSS-REFERENCE', registration_sha256=sha((HERE/'cross-reference-registration.md').read_bytes()),
                  verifier_sha256=sha(Path(__file__).read_bytes()), native_commit=a['identity']['commit'],dixtral_commit=d_commit,
                  native_source=a_src,dixtral_source=b_src, native_manifest_sha256=a['identity']['inputs']['manifest_sha256'],
                  native_config_sha256=sha(a_cfg.read_bytes()), dixtral_ledger_sha256=archive['ledger_sha256'],
                  controls=controls,result=dict(recordings=len(per_record), runtime_groups=len(runtimes), **totals),
                  changed_rows=changed, runtimes=runtimes,recordings=per_record)
    out=HERE/'cross-reference.json'
    pending=out.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=1)+'\n')
    pending.replace(out)
    print(report['result'])


if __name__ == '__main__':
    main()
