"""Bind both reduced-run benchmark tables and compare every scene for the same selected weights."""
import csv
import hashlib
import json
from pathlib import Path
from spatex_fixed4_collect_20261202 import BASE, E, table_row

METRICS = ('reference_scale_invariant_signal_noise_ratio_i', 'delta_IPD_mean', 'delta_ITD_gccphat_mean')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    outputs = {}
    rows = {}
    for side in ('A', 'B'):
        folder = E / ('eval' if side == 'A' else 'eval-B')
        select = json.loads((folder / 'selection.json').read_bytes())
        summary = folder / 'run_testsets/1_4ch_fixed.txt'
        scene, = folder.glob('per_scene/seg_2s/1_4ch_fixed/*/per_sample.csv')
        with scene.open() as stream:
            records = list(csv.DictReader(stream))
        rows[side] = {r['sample_id']:r for r in records}
        if len(rows[side]) != 500 or len(records) != 500:
            raise ValueError('expected 500 distinct scenes')
        values = table_row(summary)
        digest = sha(Path(select['checkpoint']))
        if digest != select['checkpoint_sha256']:
            raise ValueError('selected checkpoint changed')
        outputs[side] = dict(checkpoint_sha256=digest, scene_csv_sha256=sha(scene), scene_csv=str(scene),
                             summary_file=str(summary), summary_sha256=sha(summary),
                             installation=(folder/'cuda-check.txt').read_text().strip(),
                             metrics={m:values[m] for m in METRICS})
    if rows['A'].keys() != rows['B'].keys() or outputs['A']['checkpoint_sha256'] != outputs['B']['checkpoint_sha256']:
        raise ValueError('mismatched scene roster or weights')
    diff = {m:max(abs(float(rows['A'][key][m]) - float(rows['B'][key][m])) for key in rows['A']) for m in METRICS}
    result = dict(runs=outputs, scenes=500, per_scene_max_absolute_difference=diff,
                  all_scene_csv_bytes_equal=outputs['A']['scene_csv_sha256']==outputs['B']['scene_csv_sha256'])
    path = BASE / 'evidence/inputs/spatex-fixed4-benchmark-ab-20261203.json'
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
