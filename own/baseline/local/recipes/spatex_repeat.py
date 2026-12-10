"""Repeat an author's 500-scene evaluation in the separate CPU environment."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('subset', choices=['1_4ch_fixed', '3_var_match', '4_var_unmatch'])
args = parser.parse_args()
src = root/'src/spatex'
data = root/'outputs/spatex-regenerated/data'
subset = data/'seg_2s'/args.subset
dest = root/'outputs/spatex-cpu-repeat'/args.subset
dest.mkdir(parents=True, exist_ok=True)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


with (dest/'.writer.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    checkpoint = src/'experiments/spatex_variable/85.pt'
    source_commit = json.loads((base/'locks/sources.json').read_text())['spatex']['commit']
    assert subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip() == source_commit
    expected_sha = json.loads((base/'evidence/inputs/spatex-published-scenes.json').read_text())['model_sha256']
    assert sha(checkpoint) == expected_sha and sha(src/'checkpoints/spatex_variable.pt') == expected_sha
    python = root/'env/spatex/bin/python'
    command = [str(python), '-m', 'src.training.run_testsets', 'spatex_variable', '--testset_root', str(data),
               '--segment', 'seg_2s', '--subsets', args.subset, '--checkpoint', '85.pt', '--paper_metrics',
               '--eval_batch_size','2','--n_workers','0','--out_root',str(dest/'metrics'),
               '--detailed','--detailed_out_root',str(dest/'per_scene')]
    inputs = {str(p.relative_to(subset)):sha(p) for p in sorted(subset.rglob('*')) if p.is_file()}
    for name in ('mixture', 'target', 'meta'):
        assert len([p for p in inputs if p.startswith(name+'/')]) == 500
    config = dict(command=command, source_commit=source_commit, checkpoint_sha256=expected_sha,
                  config_sha256=sha(src/'experiments/spatex_variable/config.json'), inputs=inputs)
    proof = dest/'command.json'
    if proof.is_file():
        assert json.loads(proof.read_text()) == config
    else:
        proof.write_text(json.dumps(config, indent=2)+'\n')
    table = dest/'metrics'/(args.subset+'.txt')
    details = dest/'per_scene/seg_2s'/args.subset/'spatex_variable/per_sample.csv'
    if not (details.exists() and table.exists()):
        with (root/'logs'/f'spatex-cpu-repeat-{args.subset}.log').open('a') as log:
            subprocess.run(command, cwd=src, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                    CUDA_VISIBLE_DEVICES=''))
    with details.open() as stream:
        scenes = list(csv.DictReader(stream))
    assert len(scenes) == len({r['sample_key'] for r in scenes}) == 500
    assert all(r['subset'] == args.subset and Path(r['checkpoint']).resolve() == checkpoint.resolve() for r in scenes)
    rows = [line.split() for line in table.read_text().splitlines() if line and not line.startswith('#')]
    assert len(rows) == 2 and rows[1][0] == 'spatex_variable'
    receipt = dict(scenes=500, command_sha256=sha(proof), per_scene_sha256=sha(details), metrics_sha256=sha(table),
                   metrics=dict(zip(rows[0][1:], map(float, rows[1][1:]), strict=True)))
    (dest/'completed.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(args.subset, receipt['metrics']['reference_scale_invariant_signal_noise_ratio_i'], flush=True)
