"""SPATEX Strict attempt 2026-12-01 (PROTOCOL.md "Registered 2026-12-01 03:01 KST", CE1): score-independent scene-identity
checks, all required before any evaluation. No metric column and no model output is read here.

 (i)   per-scene meta of the built seg_2s sets equal, on every field the metadata file carries, to
       .artifacts/outputs/spatex-strict-search-20261201/metadata/py38-torch241/recovered/seg_2s/<subset>.jsonl
 (ii)  n_valid_mics 500/500 against the authors' src/spatex@9f9f2b5:results/per_scene/pact_full/3_var_match.csv
       (only the identifier columns sample_id and n_valid_mics are read)
 (iii) seg_6s demo indices (fixed 0, matched 9), rebuilt the same way, within +-1 LSB of the authors' published demo WAV PCM
 (iv)  thread control: the same builds with 4 threads instead of 1, reporting the count of +-1 LSB differences

Usage: env/spatex/bin/python recipes/spatex_strict_20261201_identity.py {main,thread-control} OUT_JSON
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
tree = root / 'src/spatex'
out = root / 'outputs/spatex-strict-20261201'
MAIN = out / 'Testset'
DEMO = out / 'demo-seg6/Testset'
CONTROL = out / 'thread-control-4'
SUBSETS = ('1_4ch_fixed', '3_var_match')
JSONL = root / 'outputs/spatex-strict-search-20261201/metadata/py38-torch241/recovered/seg_2s'
JSONL_SHA256 = {'1_4ch_fixed': 'a8d7ac5783d80a56449ea1b1d5ac281b9cb844686ac78aac35ee60834903fa93',
                '3_var_match': '280b031c3896c85dca669cbd8a2fe3dd74b648c2a0df320139625be81b112de7'}
AUTHOR_COMMIT = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
AUTHOR_CSV_SHA256 = {'3_var_match': '4d45fddcbda9c7f074a0c4fdc728c9000616882a2b3e2da043b3312a30000950',
                     '1_4ch_fixed': '506bc6b3a7ea58752ec2d759e92987c815bb96ea77d0eb422ade963a795629bc'}
MANIFEST_SHA256 = '88c060aebcd8f6029b6c3134de7647f8c777672edafa5e0a567f1a765642cd5a'
AUTHOR_PCM_SHA256 = {('fixed', 'mixture'): 'dab84717f69eae97d4c51978a7c4ae3be5d827ec4c19297285113c9efe7cb61d',
                     ('fixed', 'target'): 'c7ca57afc51e9717c1a95415d2b547c45f500c42594d8fa9d88f11b460172915',
                     ('matched', 'mixture'): '10d23644dbc76312feaee57a45662e99bb8bb2e2ba868b38bf886158f88d6527',
                     ('matched', 'target'): 'e8df6a4e9d05a81aea65d5123a3715516c2edfa929ecaf1008a9aa88a50a542d'}
DEMOS = (('fixed', '1_4ch_fixed', 0), ('matched', '3_var_match', 9))


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def pcm(path):
    samples, rate = sf.read(str(path), dtype='int16', always_2d=True)
    return samples, rate


def verify_manifest(testset):
    """Every file listed in <testset>.sha256 still has its recorded hash, and no file is missing from the list."""
    listing = testset.parent / (testset.name + '.sha256')
    rows = [line.split('  ', 1) for line in listing.read_text().splitlines()]
    listed = {name for _, name in rows}
    present = {str(p.relative_to(testset.parent)) for p in testset.rglob('*') if p.is_file()}
    assert listed == present, 'manifest and directory differ'
    assert all(sha(testset.parent / name) == digest for digest, name in rows)
    return dict(manifest=str(listing), manifest_sha256=sha(listing), files=len(rows))


def check_i():
    result = {}
    for subset in SUBSETS:
        jsonl = JSONL / (subset + '.jsonl')
        assert sha(jsonl) == JSONL_SHA256[subset]
        rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
        assert [r['index'] for r in rows] == list(range(500))
        files = sorted((MAIN / 'seg_2s' / subset / 'meta').glob('*.json'))
        assert [p.stem for p in files] == ['%06d' % i for i in range(500)]
        common_fields = None
        equal = {}
        unequal_scenes = []
        meta_only = {}
        for path, row in zip(files, rows):
            meta = json.loads(path.read_text())
            fields = sorted(set(meta) & set(row))
            if common_fields is None:
                common_fields = fields
            assert fields == common_fields, (path, fields)
            ok = True
            for field in fields:
                same = meta[field] == row[field]
                equal[field] = equal.get(field, 0) + int(same)
                ok = ok and same
            if not ok:
                unequal_scenes.append(path.stem)
            for field in sorted(set(meta) - set(row)):
                meta_only.setdefault(field, set()).add(json.dumps(meta[field]))
        result[subset] = dict(
            jsonl=str(jsonl), jsonl_sha256=sha(jsonl), scenes=len(files), compared_fields=common_fields,
            equal={f: '%d/%d' % (v, len(files)) for f, v in equal.items()},
            scenes_with_any_difference=unequal_scenes,
            fields_only_in_built_meta={f: sorted(v) for f, v in meta_only.items()},
            passed=not unequal_scenes and all(v == len(files) for v in equal.values()))
    return result


def author_csv(subset):
    blob = subprocess.check_output(['git', '-C', str(tree), 'show',
                                    '%s:results/per_scene/pact_full/%s.csv' % (AUTHOR_COMMIT, subset)])
    assert sha_bytes(blob) == AUTHOR_CSV_SHA256[subset]
    rows = list(csv.DictReader(io.StringIO(blob.decode())))
    # Only identifier columns are read.
    return [(r['sample_id'], int(r['n_valid_mics'])) for r in rows]


def check_ii():
    result = {}
    for subset in ('3_var_match', '1_4ch_fixed'):
        author = author_csv(subset)
        assert [i for i, _ in author] == ['%06d' % i for i in range(500)]
        ours = [json.loads((MAIN / 'seg_2s' / subset / 'meta' / (i + '.json')).read_text())['n_valid_mics']
                for i, _ in author]
        equal = sum(a == b for (_, a), b in zip(author, ours))
        result[subset] = dict(author_csv='src/spatex@%s:results/per_scene/pact_full/%s.csv' % (AUTHOR_COMMIT[:7], subset),
                              author_csv_sha256=AUTHOR_CSV_SHA256[subset], columns_read=['sample_id', 'n_valid_mics'],
                              n_valid_mics_equal='%d/500' % equal, author_values=sorted({a for _, a in author}),
                              passed=equal == 500)
    result['3_var_match']['registered_check'] = True
    result['1_4ch_fixed']['registered_check'] = False
    result['1_4ch_fixed']['note'] = 'reported only: the column is the constant 4 and carries no scene fingerprint'
    return result


def demo_compare(testset):
    manifest = tree / 'docs/demo/manifest.json'
    assert sha(manifest) == MANIFEST_SHA256
    scenes = {s['id']: s for s in json.loads(manifest.read_text())['scenes']}
    result = {}
    for name, subset, index in DEMOS:
        scene = scenes[name]
        assert scene['subset'] == subset and int(scene['source_scene']) == index
        meta = json.loads((testset / 'seg_6s' / subset / 'meta' / ('%06d.json' % index)).read_text())
        n = meta['n_valid_mics']
        published = dict(
            azimuth=meta['azim_deg'] == scene['azimuth'], rt60=meta['rt60'] == scene['rt60'],
            input_sir_db=meta['sir_db'] == scene['input_sir_db'], microphones=n == scene['microphones'],
            geometry=meta['geometry_type'] == scene['geometry'],
            mic_xyz_max_abs_error_m=float(np.max(np.abs(np.asarray(meta['mic_xyz']) - np.asarray(scene['mic_xyz'])))))
        roles = {}
        for role in ('mixture', 'target'):
            author_file = root / 'data/spatex-author-scenes' / ('%s-%s.wav' % (name, role))
            assert sha(author_file) == scene['source_hashes'][role]
            author, author_rate = pcm(author_file)
            assert sha_bytes(author.astype('<i2').tobytes()) == AUTHOR_PCM_SHA256[(name, role)]
            built_file = testset / 'seg_6s' / subset / role / ('%06d.wav' % index)
            built, rate = pcm(built_file)
            assert rate == author_rate == 8000 and built.shape == author.shape == (48000, n)
            delta = built.astype(np.int32) - author.astype(np.int32)
            roles[role] = dict(author_wav_sha256=sha(author_file), author_pcm_sha256=AUTHOR_PCM_SHA256[(name, role)],
                               built_wav=str(built_file), built_wav_sha256=sha(built_file),
                               built_pcm_sha256=sha_bytes(built.astype('<i2').tobytes()), samples=int(delta.size),
                               different_samples=int(np.count_nonzero(delta)),
                               samples_off_by_one=int(np.count_nonzero(np.abs(delta) == 1)),
                               max_abs_pcm16_difference=int(np.max(np.abs(delta))))
        result[name] = dict(subset=subset, index=index, sample_seed=meta['sample_seed'], published_fields_equal=published,
                            signals=roles,
                            passed=all(r['max_abs_pcm16_difference'] <= 1 for r in roles.values()))
    return result


def compare_builds(first, second):
    """Per-file PCM comparison of two builds of the same scenes (meta must be byte-identical)."""
    summary = {}
    for segment_dir in sorted(first.glob('seg_*')):
        for subset_dir in sorted(segment_dir.iterdir()):
            other = second / segment_dir.name / subset_dir.name
            key = '%s/%s' % (segment_dir.name, subset_dir.name)
            meta_equal = sum((subset_dir / 'meta' / p.name).read_bytes() == (other / 'meta' / p.name).read_bytes()
                             for p in sorted((subset_dir / 'meta').glob('*.json')))
            entry = dict(scenes=len(list((subset_dir / 'meta').glob('*.json'))), meta_byte_identical=meta_equal)
            for role in ('mixture', 'target', 'enrollment'):
                files = sorted((subset_dir / role).glob('*.wav'))
                differing_files = samples = off_by_one = beyond = 0
                largest = 0
                for path in files:
                    a, _ = pcm(path)
                    b, _ = pcm(other / role / path.name)
                    assert a.shape == b.shape
                    delta = np.abs(a.astype(np.int32) - b.astype(np.int32))
                    count = int(np.count_nonzero(delta))
                    differing_files += int(count > 0)
                    samples += int(delta.size)
                    off_by_one += int(np.count_nonzero(delta == 1))
                    beyond += int(np.count_nonzero(delta > 1))
                    largest = max(largest, int(delta.max()))
                entry[role] = dict(files=len(files), files_with_differences=differing_files, samples=samples,
                                   samples_off_by_one_lsb=off_by_one, samples_off_by_more_than_one_lsb=beyond,
                                   max_abs_pcm16_difference=largest)
            summary[key] = entry
    return summary


def main():
    mode, target = sys.argv[1], Path(sys.argv[2])
    assert not target.exists()
    if mode == 'main':
        record = dict(main_testset=verify_manifest(MAIN), demo_testset=verify_manifest(DEMO),
                      check_i=check_i(), check_ii=check_ii(), check_iii=demo_compare(DEMO))
        record['passed_i'] = all(v['passed'] for v in record['check_i'].values())
        record['passed_ii'] = record['check_ii']['3_var_match']['passed']
        record['passed_iii'] = all(v['passed'] for v in record['check_iii'].values())
        record['passed_i_to_iii'] = record['passed_i'] and record['passed_ii'] and record['passed_iii']
    else:
        record = dict(
            description='Thread control (iv): the same wrapper and builder commands with OMP/MKL/PRA_NUM_THREADS=4 '
                        '(torch 4 threads, pyroomacoustics 4 threads) instead of 1; counts only, no pass/fail.',
                        control_seg2=verify_manifest(CONTROL / 'seg2/Testset'),
                        control_seg6=verify_manifest(CONTROL / 'seg6/Testset'),
                        one_vs_four_threads_seg2=compare_builds(MAIN, CONTROL / 'seg2/Testset'),
                        one_vs_four_threads_seg6=compare_builds(DEMO, CONTROL / 'seg6/Testset'),
                        demo_against_authors_four_threads=demo_compare(CONTROL / 'seg6/Testset'))
    record['script_sha256'] = sha(Path(__file__))
    target.write_text(json.dumps(record, indent=2) + '\n')
    brief = {k: v for k, v in record.items() if k.startswith('passed')}
    print(json.dumps(brief if brief else record, indent=1)[:6000])
    if mode == 'main' and not record['passed_i_to_iii']:
        sys.exit(1)


if __name__ == '__main__':
    main()
