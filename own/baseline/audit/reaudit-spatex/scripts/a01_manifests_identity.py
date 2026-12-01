"""Re-audit SPATEX Strict 2026-12-01, step 1 (CPU, read-only): manifests and scene-identity checks re-done with
independent code.

  - Testset / demo-seg6 manifests: every file re-hashed, listing == directory.
  - (i)  built seg_2s meta vs the search jsonl (our own earlier regeneration, NOT an author record).
  - (ii) n_valid_mics vs the authors' per-scene CSVs (git show 9f9f2b5).
  - (iii) demo seg_6s: the 'author' WAVs are tied back to the official tree (per-mic demo WAVs at 9d0cd2d5 and the
        manifest's source_hashes), then compared with the built seg_6s files.
  - seg_2s vs seg_6s meta for the demo indices (are the demo scenes the evaluated scenes?).
Usage: env/spatex/bin/python -B -s a01_manifests_identity.py OUT_JSON
"""
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

R = Path('/home/yereum/speech-official-XyMSS1')
TREE = R / 'src/spatex'
O = R / 'outputs/spatex-strict-20261201'
SEARCH = R / 'outputs/spatex-strict-search-20261201/metadata/py38-torch241/recovered/seg_2s'
AUTHOR_COMMIT = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def git_show(commit, path):
    return subprocess.check_output(['git', '-C', str(TREE), 'show', '%s:%s' % (commit, path)])


def manifest(testset):
    listing = testset.parent / (testset.name + '.sha256')
    rows = [l.split('  ', 1) for l in listing.read_text().splitlines()]
    listed = {n: d for d, n in rows}
    present = {str(p.relative_to(testset.parent)) for p in testset.rglob('*') if p.is_file()}
    bad = [n for n, d in listed.items() if fsha(testset.parent / n) != d]
    return dict(listing=str(listing), listing_sha256=fsha(listing), files_listed=len(listed),
                files_present=len(present), listing_equals_directory=set(listed) == present, hash_mismatches=bad)


def check_i():
    out = {}
    for subset in ('1_4ch_fixed', '3_var_match'):
        jl = SEARCH / (subset + '.jsonl')
        rows = [json.loads(l) for l in jl.read_text().splitlines()]
        metas = [json.loads((O / 'Testset/seg_2s' / subset / 'meta' / ('%06d.json' % i)).read_text()) for i in range(500)]
        fields = sorted(set(metas[0]) & set(rows[0]))
        eq = {f: sum(m[f] == r[f] for m, r in zip(metas, rows)) for f in fields}
        out[subset] = dict(jsonl_sha256=fsha(jl), jsonl_first_row_keys=sorted(rows[0]), compared_fields=fields,
                           equal=eq, index_alignment=[r['index'] for r in rows] == list(range(500)))
    # Provenance of the jsonl: which tool wrote it? (look for a sibling record)
    out['jsonl_dir_listing'] = sorted(str(p.relative_to(SEARCH.parents[2])) for p in SEARCH.parents[2].rglob('*') if p.is_file())[:40]
    return out


def check_ii():
    out = {}
    for subset in ('1_4ch_fixed', '3_var_match'):
        blob = git_show(AUTHOR_COMMIT, 'results/per_scene/pact_full/%s.csv' % subset)
        rows = list(csv.DictReader(io.StringIO(blob.decode())))
        ours = [json.loads((O / 'Testset/seg_2s' / subset / 'meta' / ('%06d.json' % i)).read_text())['n_valid_mics']
                for i in range(500)]
        out[subset] = dict(csv_sha256=sha(blob), columns=list(rows[0].keys()),
                           sample_ids_in_order=[r['sample_id'] for r in rows] == ['%06d' % i for i in range(500)],
                           sample_key_subset=sorted({r['sample_key'].split('/')[0] for r in rows}),
                           n_valid_equal=sum(int(r['n_valid_mics']) == o for r, o in zip(rows, ours)),
                           author_n_valid_histogram={k: sum(int(r['n_valid_mics']) == k for r in rows) for k in range(2, 9)})
    return out


def check_iii():
    man_bytes = (TREE / 'docs/demo/manifest.json').read_bytes()
    man_git = git_show('9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05', 'docs/demo/manifest.json')
    scenes = {s['id']: s for s in json.loads(man_bytes)['scenes']}
    out = dict(manifest_sha256=sha(man_bytes), manifest_equals_commit_blob=man_bytes == man_git)
    for name, subset, idx in (('fixed', '1_4ch_fixed', 0), ('matched', '3_var_match', 9)):
        sc = scenes[name]
        res = dict(source_scene=sc['source_scene'], published_microphones=sc['microphones'], selection=json.loads(man_bytes)['selection'])
        meta6 = json.loads((O / 'demo-seg6/Testset/seg_6s' / subset / 'meta' / ('%06d.json' % idx)).read_text())
        meta2 = json.loads((O / 'Testset/seg_2s' / subset / 'meta' / ('%06d.json' % idx)).read_text())
        res['published_vs_built_seg6'] = dict(
            azimuth=[sc['azimuth'], meta6['azim_deg'], sc['azimuth'] == meta6['azim_deg']],
            rt60=[sc['rt60'], meta6['rt60'], sc['rt60'] == meta6['rt60']],
            sir=[sc['input_sir_db'], meta6['sir_db'], sc['input_sir_db'] == meta6['sir_db']],
            n=[sc['microphones'], meta6['n_valid_mics']], geometry=[sc['geometry'], meta6['geometry_type']],
            mic_xyz_max_abs=float(np.max(np.abs(np.asarray(sc['mic_xyz']) - np.asarray(meta6['mic_xyz'])))))
        res['evaluated_seg2_same_index_differs_from_demo'] = dict(
            azimuth_seg2=meta2['azim_deg'], rt60_seg2=meta2['rt60'], sir_seg2=meta2['sir_db'], n_seg2=meta2['n_valid_mics'],
            same_as_demo=meta2['azim_deg'] == meta6['azim_deg'] and meta2['rt60'] == meta6['rt60'])
        for role in ('mixture', 'target'):
            author_file = R / 'data/spatex-author-scenes' / ('%s-%s.wav' % (name, role))
            a, ra = sf.read(str(author_file), dtype='int16', always_2d=True)
            # tie the author file to the per-mic demo WAVs committed in the official tree
            per_mic = []
            demo_role = 'reference' if role == 'target' else 'mixture'
            for k in range(a.shape[1]):
                blob = git_show('9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05', 'docs/demo/audio/%s/%s_mic%d.wav' % (name, demo_role, k + 1))
                x, rx = sf.read(io.BytesIO(blob), dtype='int16', always_2d=True)
                per_mic.append(x[:, 0])
            per_mic = np.stack(per_mic, 1)
            b, rb = sf.read(str(O / 'demo-seg6/Testset/seg_6s' / subset / role / ('%06d.wav' % idx)), dtype='int16', always_2d=True)
            d = b.astype(np.int32) - a.astype(np.int32)
            res[role] = dict(author_file_sha256=fsha(author_file), manifest_source_hash=sc['source_hashes'][role],
                             author_file_matches_manifest_hash=fsha(author_file) == sc['source_hashes'][role],
                             author_pcm_equals_committed_per_mic_demo_wavs=bool(per_mic.shape == a.shape and np.array_equal(per_mic, a)),
                             shape=list(a.shape), built_shape=list(b.shape), samples=int(d.size),
                             differing=int(np.count_nonzero(d)), max_abs=int(np.abs(d).max()),
                             differing_fraction=float(np.count_nonzero(d) / d.size))
        out[name] = res
    return out


def main():
    target = Path(sys.argv[1])
    rec = dict(
        manifests=dict(Testset=manifest(O / 'Testset'), demo_seg6=manifest(O / 'demo-seg6/Testset')),
        check_i=check_i(), check_ii=check_ii(), check_iii=check_iii())
    target.write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec, indent=1)[:12000])


if __name__ == '__main__':
    main()
