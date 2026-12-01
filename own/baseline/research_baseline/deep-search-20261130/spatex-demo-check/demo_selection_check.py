"""Test the recovered per-scene seed rule against the official demo selection rule
(scripts/build_demo.py@9d0cd2d5: first saved seg_6s scene in filename order whose
geometry_type and n_valid_mics match). Stops each scene right after the array draw;
no room simulation, no model, nothing written outside the output path given."""
import hashlib, json, sys
from pathlib import Path
from unittest.mock import patch

src = Path(sys.argv[1]); libri = Path(sys.argv[2]); out = Path(sys.argv[3])
sys.path.insert(0, str(src))
from src.training import build_testsets as builder, dataset

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
pinned = {'dataset.py': '624e744ded3792475a0094eb41d9ba554ddfcc2a554e237feb6a586f218c1d01',
          'build_testsets.py': '717d54c7cfc10756ccf4508eb339113a354f59a845e70ff6a485d0ec97ae5855'}
assert sha(dataset.__file__) == pinned['dataset.py'] and sha(builder.__file__) == pinned['build_testsets.py']
builder.COMMON['input_dir'] = str(libri)
manifest = json.loads((src / 'docs/demo/manifest.json').read_text())
demo_script = src / 'scripts/build_demo.py'

class Stop(Exception): pass

def recovered(seed, epoch, index):
    assert epoch == 0 and seed == 42
    return seed + index

released = dataset._compose_sample_seed
result = dict(question='Is each published demo scene the FIRST seg_6s scene (filename order) with its geometry and microphone count, as scripts/build_demo.py selects, under each seed rule?',
              demo_manifest_sha256=sha(src / 'docs/demo/manifest.json'), build_demo_sha256=sha(demo_script),
              dataset_sha256=pinned['dataset.py'], builder_sha256=pinned['build_testsets.py'], python=sys.executable, rules={})
for rule_name, rule in (('recovered_42_plus_index', recovered), ('released_composed_seed', released)):
    rows = []
    with patch.object(dataset, '_compose_sample_seed', rule):
        for demo in manifest['scenes']:
            published = int(demo['source_scene'])
            ds, _ = builder._make_dataset(6.0, 500, builder._subset_configs()[demo['subset']])
            original = ds._sample_array
            seen = []
            def capture(*a, **k):
                n, geom, xyz = original(*a, **k)
                seen.append((int(n), geom))
                raise Stop()
            scanned = []
            first = None
            with patch.object(ds, '_sample_array', capture):
                for idx in range(0, 60):
                    try: ds[idx]
                    except Stop: pass
                    n, geom = seen[-1]
                    scanned.append(dict(index=idx, n_valid_mics=n, geometry_type=geom))
                    if geom == demo['geometry'] and n == demo['microphones']:
                        first = idx; break
            rows.append(dict(scene=demo['id'], subset=demo['subset'], target=[demo['geometry'], demo['microphones']],
                             published_source_scene=published, first_match_index=first,
                             consistent=(first == published), scanned=scanned))
    result['rules'][rule_name] = rows
out.write_text(json.dumps(result, indent=1) + '\n')
for k, rows in result['rules'].items():
    print(k, [(r['scene'], r['published_source_scene'], r['first_match_index'], r['consistent']) for r in rows])
