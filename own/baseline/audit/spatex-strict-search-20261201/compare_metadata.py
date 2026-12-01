"""Field-by-field comparison of regenerated SPATEX scene metadata (no scores used).

Inputs (read-only): metadata JSONL from regen_metadata.py; scenes written by the UNMODIFIED
builder (Track B default seed; Phase-1 recovered-seed sets); the authors' per-scene CSVs
(src/spatex@9f9f2b5:results/per_scene/*); the authors' demo manifest (docs/demo/manifest.json).
Only identifiers and scene parameters are compared: never a metric column.
Usage: compare_metadata.py SRC META_DIR TRACKB_SEG2 RECOVERED_SEG2 ROSTER_JSON OUT_JSON
"""
import csv
import hashlib
import io
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

src, meta_dir, trackb, recovered_dir, roster_json, out = sys.argv[1:7]
meta_dir = Path(meta_dir)
SUBSETS = ('1_4ch_fixed', '3_var_match', '4_var_unmatch')
AUTHOR_COMMIT = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
MODELS = ('pact_full', 'independent_full', 'pact_pcm', 'pact_ipd', 'pact_coherence', 'pact_fixed4')


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def git_show(rev_path):
    return subprocess.check_output(['git', '-C', src, 'show', rev_path])


def binom_tail(k, n, p):
    """P(X >= k), X ~ Binomial(n, p), in log10 for tiny values."""
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log(1 - p) for i in range(k, n + 1)]
    m = max(logs)
    return (m + math.log(sum(math.exp(x - m) for x in logs))) / math.log(10)


result = dict(inputs={}, validation_against_unmodified_builder={}, author_csv={}, demo_scenes={},
              seg2_vs_seg6_prefix={}, fixed_vs_matched_prefix={}, unmatched_random_geometry={})
rules = ('released', 'recovered')
regen = {r: {s: load_jsonl(meta_dir / r / 'seg_2s' / (s + '.jsonl')) for s in SUBSETS} for r in rules}
regen6 = {r: {s: load_jsonl(meta_dir / r / 'seg_6s' / (s + '.jsonl')) for s in SUBSETS} for r in rules}
for r in rules:
    for seg in ('seg_2s', 'seg_6s'):
        for s in SUBSETS:
            p = meta_dir / r / seg / (s + '.jsonl')
            result['inputs'][f'{r}/{seg}/{s}'] = sha_bytes(p.read_bytes())

# 1) The metadata-only path equals scenes written by the unmodified builder.
FIELDS = ('n_valid_mics', 'geometry_type', 'sample_seed', 'azim_deg', 'source_azimuths_deg',
          'mic_xyz', 'rt60', 'sir_db')
for rule, root in (('released', Path(trackb)), ('recovered', Path(recovered_dir))):
    for s in SUBSETS:
        files = sorted((root / s / 'meta').glob('*.json'))
        rows = {r['index']: r for r in regen[rule][s]}
        eq = {f: 0 for f in FIELDS}
        for p in files:
            ref = json.loads(p.read_text())
            row = rows[int(p.stem)]
            for f in FIELDS:
                eq[f] += int(ref[f] == row[f])
        result['validation_against_unmodified_builder'][f'{rule}/{s}'] = dict(
            reference=str(root / s / 'meta'), files=len(files),
            equal={f: f'{v}/{len(files)}' for f, v in eq.items()})
roster = json.loads(Path(roster_json).read_text())
rows = {r['index']: r for r in regen['recovered']['4_var_unmatch']}
utt_eq = geo_eq = n_eq = 0
for rr in roster['rows']:
    row = rows[int(rr['scene'])]
    utts = [row['target_utt'], row['enrollment_utt']] + row['interferer_utts']
    utt_eq += int(utts == rr['source_utterances'])
    geo_eq += int(row['geometry_type'] == rr['geometry'])
    n_eq += int(row['n_valid_mics'] == rr['microphones'])
result['validation_against_unmodified_builder']['recovered/4_var_unmatch roster-500 evidence'] = dict(
    reference=roster_json, rows=len(roster['rows']),
    equal=dict(source_utterances=f'{utt_eq}/500', geometry_type=f'{geo_eq}/500', n_valid_mics=f'{n_eq}/500'))

# 2) Authors' per-scene CSVs: which columns identify a scene, and the count roster.
for model in MODELS:
    for s in SUBSETS:
        try:
            blob = git_show(f'{AUTHOR_COMMIT}:results/per_scene/{model}/{s}.csv')
        except subprocess.CalledProcessError:
            continue
        rdr = list(csv.DictReader(io.StringIO(blob.decode())))
        header = list(rdr[0].keys())
        ids_ok = all(r['sample_id'] == f'{i:06d}' and r['scene_id'] == r['sample_id']
                     and r['sample_key'] == f'{s}/{i:06d}' for i, r in enumerate(rdr))
        author_n = [int(r['n_valid_mics']) for r in rdr]
        entry = dict(sha256=sha_bytes(blob), rows=len(rdr), header=header,
                     identifier_columns=['sample_id', 'scene_id', 'sample_key', 'n_valid_mics'],
                     ids_are_index_only=ids_ok, n_valid_mics_values=sorted(set(author_n)))
        for rule in rules:
            ours = [r['n_valid_mics'] for r in regen[rule][s]]
            k = sum(a == b for a, b in zip(author_n, ours))
            entry[f'n_valid_mics_equal_{rule}'] = f'{k}/{len(rdr)}'
            if len(set(author_n)) > 1:
                entry[f'chance_log10_P_at_least_{rule}'] = round(binom_tail(k, len(rdr), 1 / 7), 2)
        result['author_csv'][f'{model}/{s}'] = entry
a3 = [r['n_valid_mics'] for r in csv.DictReader(io.StringIO(git_show(
    f'{AUTHOR_COMMIT}:results/per_scene/pact_full/3_var_match.csv').decode()))]
a4 = [r['n_valid_mics'] for r in csv.DictReader(io.StringIO(git_show(
    f'{AUTHOR_COMMIT}:results/per_scene/pact_full/4_var_unmatch.csv').decode()))]
result['author_csv']['note_3_vs_4_columns_identical'] = f'{sum(a == b for a, b in zip(a3, a4))}/500'

# 3) The three published demo scenes (seg_6s), every published field.
manifest = json.loads(Path(src, 'docs/demo/manifest.json').read_text())
result['inputs']['demo_manifest'] = sha_bytes(Path(src, 'docs/demo/manifest.json').read_bytes())
for scene in manifest['scenes']:
    idx = int(scene['source_scene'])
    per_rule = {}
    for rule in rules:
        row = {r['index']: r for r in regen6[rule][scene['subset']]}[idx]
        xyz_err = None
        if row['n_valid_mics'] == scene['microphones']:
            xyz_err = max(abs(a - b) for pa, pb in zip(row['mic_xyz'], scene['mic_xyz']) for a, b in zip(pa, pb))
        per_rule[rule] = dict(
            sample_seed=row['sample_seed'],
            azimuth_equal=row['azim_deg'] == scene['azimuth'],
            rt60_equal=row['rt60'] == scene['rt60'],
            sir_db_equal=row['sir_db'] == scene['input_sir_db'],
            n_valid_mics_equal=row['n_valid_mics'] == scene['microphones'],
            geometry_type_equal=row['geometry_type'] == scene['geometry'],
            mic_xyz_max_abs_error_m=xyz_err,
            regenerated=dict(azimuth=row['azim_deg'], rt60=row['rt60'], sir_db=row['sir_db'],
                             n=row['n_valid_mics'], geometry=row['geometry_type'],
                             array_param=row['array_param'],
                             utterances=[row['target_utt'], row['enrollment_utt']] + row['interferer_utts']))
    result['demo_scenes'][scene['id']] = dict(subset=scene['subset'], index=idx, rules=per_rule)

# 4) Is the seg_6s demo evidence about the same draws as seg_2s? (prefix alignment)
for rule in rules:
    for s in SUBSETS:
        r2 = {r['index']: r for r in regen[rule][s]}
        r6 = regen6[rule][s]
        same_utts = sum((r['target_utt'], r['enrollment_utt'], tuple(r['interferer_utts'])) ==
                        (r2[r['index']]['target_utt'], r2[r['index']]['enrollment_utt'],
                         tuple(r2[r['index']]['interferer_utts'])) for r in r6)
        same_az = sum(r['source_azimuths_deg'] == r2[r['index']]['source_azimuths_deg'] for r in r6)
        same_after = sum((r['rt60'], r['sir_db']) == (r2[r['index']]['rt60'], r2[r['index']]['sir_db']) for r in r6)
        result['seg2_vs_seg6_prefix'][f'{rule}/{s}'] = dict(
            indices=f"0-{len(r6) - 1}", same_utterances=same_utts, same_azimuths=same_az,
            same_rt60_and_sir=same_after)
# fixed index i vs matched index i share every draw before the array draw (same seed, same code)
for rule in rules:
    f, m, u = (regen[rule][s] for s in SUBSETS)
    result['fixed_vs_matched_prefix'][rule] = dict(
        same_utterances_and_crops=sum(a['crops'] == b['crops'] for a, b in zip(f, m)),
        same_azimuths=sum(a['source_azimuths_deg'] == b['source_azimuths_deg'] for a, b in zip(f, m)),
        same_azimuths_matched_vs_unmatched=sum(a['source_azimuths_deg'] == b['source_azimuths_deg'] for a, b in zip(m, u)),
        same_n_valid_mics_matched_vs_unmatched=sum(a['n_valid_mics'] == b['n_valid_mics'] for a, b in zip(m, u)),
        same_rt60_fixed_vs_matched=sum(a['rt60'] == b['rt60'] for a, b in zip(f, m)))


# 5) Random-array aperture: code definition vs paper text ("maximum distance between any pair").
def maxdist(xyz):
    return max(math.dist(a, b) for a, b in itertools.combinations(xyz, 2))


demo = [s for s in manifest['scenes'] if s['id'] == 'unmatched'][0]
rec6 = {r['index']: r for r in regen6['recovered']['4_var_unmatch']}[int(demo['source_scene'])]
ratios = sorted(maxdist(r['mic_xyz']) / r['array_param'] for r in regen['recovered']['4_var_unmatch']
                if r['geometry_type'] == 'random')
q = lambda p: ratios[min(len(ratios) - 1, int(p * len(ratios)))]
result['unmatched_random_geometry'] = dict(
    demo_index=int(demo['source_scene']),
    aperture_drawn_by_python_rng_m=rec6['array_param'],
    published_max_pair_distance_m=maxdist(demo['mic_xyz']),
    published_ratio=maxdist(demo['mic_xyz']) / rec6['array_param'],
    current_code_prediction_max_pair_distance_m=maxdist(rec6['mic_xyz']),
    current_code_prediction_ratio=maxdist(rec6['mic_xyz']) / rec6['array_param'],
    current_code_ratio_quantiles_seg2_random_scenes=dict(n=len(ratios), q05=q(0.05), q50=q(0.5), q95=q(0.95),
                                                         min=ratios[0], max=ratios[-1]),
    published_extent_xyz_m=[max(p[i] for p in demo['mic_xyz']) - min(p[i] for p in demo['mic_xyz']) for i in range(3)])
Path(out).write_text(json.dumps(result, indent=1) + '\n')
print(json.dumps(result['validation_against_unmodified_builder'], indent=0)[:3000])
