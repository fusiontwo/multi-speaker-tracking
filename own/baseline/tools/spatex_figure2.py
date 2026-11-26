"""Reproduce Figure 2's signed DOA offsets using the released variable-array checkpoint."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/spatex'
subset = '1_4ch_fixed'
scenes = root/'outputs/spatex-regenerated/data/seg_2s'/subset
checkpoint = source/'checkpoints/spatex_variable.pt'
checkpoint_hash = '99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
offsets = (0, -5, 5, -10, 10, -15, 15)
metrics = {'SI_SNRi_dB': 'reference_scale_invariant_signal_noise_ratio_i', 'DOA_drift_deg': 'mean_doa_drift_deg'}
evidence = base/'evidence/inputs'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def published():
    historical = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
    raw = subprocess.check_output(['git','-C',source,'show',historical+':results/figure2_signed.csv'])
    paper = root/'docs/spatex.pdf'
    assert sha(paper) == read(evidence/'spatex-checkpoint-coverage.json')['paper_sha256']
    signed = {}
    magnitudes = {}
    for variant, epoch in [('variable-array',85), ('fixed-4',97)]:
        entries = [r for r in csv.DictReader(io.StringIO(raw.decode())) if r['model'] == f'PACT ({variant} training)']
        assert len(entries) == 7 and all(r['checkpoint'] == f'{epoch}.pt' and int(r['n_scenes']) == int(r['n_valid_doa']) == 500 for r in entries)
        values = {int(float(r['offset_deg'])): dict(SI_SNRi_dB=float(r['si_snri_db']), DOA_drift_deg=float(r['output_label_doa_drift_deg'])) for r in entries}
        assert values.keys() == set(offsets)
        signed[variant] = values
        magnitudes[variant] = {a: {k: statistics.mean(values[s][k] for s in values if abs(s)==a) for k in metrics} for a in (0,5,10,15)}
    return dict(revision=historical, signed_csv_sha256=hashlib.sha256(raw).hexdigest(),
                paper_sha256=sha(paper), signed=signed, magnitudes=magnitudes)


def directory(device):
    return root/'outputs'/('spatex-figure2-'+device)


def verify_offset(folder, count, offset, python, full_wave_readback=False):
    result = folder/'spatex_variable'/subset
    manifest = read(result/'manifest.json')
    assert manifest['num_samples'] == count and manifest['offsets_deg'] == [offset]
    assert manifest['estimator'] == 'srp_phat' and manifest['signal_metric_scope'] == 'reference_channel_0'
    assert not manifest['use_amp'] and Path(manifest['testset']) == scenes
    assert Path(manifest['checkpoint']) == checkpoint and manifest['checkpoint_epoch'] == 85 and sha(checkpoint) == checkpoint_hash
    cache = Path(manifest['label_cache'])
    assert read(cache.with_suffix('.json'))['num_samples'] == count
    wav = folder/'waveforms'
    recorded = read(wav/'recordings.json')
    assert Path(recorded['python']) == python
    with (result/'per_sample.csv').open() as stream:
        items = list(csv.DictReader(stream))
    with (result/'summary.csv').open() as stream:
        summary, = csv.DictReader(stream)
    ids = {r['sample_id'] for r in items}
    assert len(ids) == len(items) == count and ids == recorded['outputs'].keys()
    assert ids == {f'{i:06d}' for i in range(count)}
    assert all(float(r['doa_offset_deg']) == offset and r['subset'] == subset and
               int(r['n_valid_mics']) == 4 and Path(r['checkpoint']) == checkpoint for r in items)
    if full_wave_readback:
        for uid in ids:
            assert sha(wav/(uid+'.npz')) == recorded['outputs'][uid]['file_sha256']
    valid = [float(r['doa_drift_deg']) for r in items if r['label_valid_estimation']=='True' and r['output_valid_estimation']=='True']
    values = dict(SI_SNRi_dB=statistics.mean(float(r[metrics['SI_SNRi_dB']]) for r in items),
                  DOA_drift_deg=statistics.mean(valid))
    assert int(summary['n_samples']) == count and int(summary['n_valid']) == len(valid)
    assert all(math.isclose(v, float(summary[metrics[k]]), abs_tol=1e-8) for k,v in values.items())
    return dict(count=count, valid=len(valid), values=values, per_scene_sha256=sha(result/'per_sample.csv'),
                summary_sha256=sha(result/'summary.csv'), manifest_sha256=sha(result/'manifest.json'),
                output_receipts_sha256=sha(wav/'recordings.json'), label_cache_sha256=sha(cache))


def measured_magnitudes(device):
    folder = directory(device)
    python = root/'env'/('spatex-gpu' if device=='cuda' else 'spatex')/'bin/python'
    done = {}
    for offset in offsets:
        dest = folder/f'offset-{offset:+d}'
        if (dest/'completed.json').is_file():
            raw = verify_offset(dest,500,offset,python)
            assert raw == read(dest/'completed.json')
            assert read(dest/'command.json')['input_manifest_sha256'] == sha(folder/'command.json')
            done[offset] = raw['values']
    result = {}
    for magnitude in (0,5,10,15):
        pair = {v for v in offsets if abs(v)==magnitude}
        if pair <= done.keys():
            result[magnitude] = {k: statistics.mean(done[s][k] for s in pair) for k in metrics}
    return result


def measure(device):
    folder = directory(device)
    folder.mkdir(exist_ok=True)
    python = root/'env'/('spatex-gpu' if device=='cuda' else 'spatex')/'bin/python'
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    revision = read(base/'locks/sources.json')['spatex']['commit']
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==revision
    subprocess.run(['git','-C',source,'diff','--quiet',revision,'--','src','configs'],check=True)
    assert sha(checkpoint)==checkpoint_hash
    with (folder/'.run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        inputs = {str(p.relative_to(scenes)):sha(p) for p in sorted(scenes.rglob('*')) if p.is_file()}
        for part in ('mixture','target','enrollment','meta'):
            assert sum(k.startswith(part+'/') for k in inputs)==500
        identity = dict(python=str(python), source_commit=revision, checkpoint_sha256=checkpoint_hash, files=inputs)
        origin = folder/'command.json'
        if origin.exists():
            assert read(origin)==identity
        else:
            write(origin,identity)
        common = ['--project_root',source,'--testset',scenes,'--num_samples','500','--label_cache',folder/'labels.csv',
                  '--device','cuda:0' if device=='cuda' else 'cpu','--n_workers','0','--batch_size','2']
        if not (folder/'labels.json').is_file():
            with (root/'logs'/f'spatex-figure2-{device}-labels.log').open('a') as log:
                subprocess.run([python,'-m','src.training.eval_doa_preservation','--build_label_cache','--output_root',folder,*common],
                               cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        for offset in offsets:
            dest = folder/f'offset-{offset:+d}'
            dest.mkdir(exist_ok=True)
            receipt = dest/'completed.json'
            if receipt.is_file():
                assert read(receipt) == verify_offset(dest,500,offset,python)
                continue
            cmd = list(map(str,[python,base/'recipes/spatex_figure2.py','spatex_variable','--offsets',offset,
                                '--pretrain_path',checkpoint,'--output_root',dest,*common]))
            write(dest/'command.json',dict(command=cmd,source_commit=revision,input_manifest_sha256=sha(origin)))
            with (root/'logs'/f'spatex-figure2-{device}-{offset:+d}.log').open('a') as log, (root/'large-gpu.lock').open('a') as gpu:
                if device=='cuda':
                    fcntl.flock(gpu,fcntl.LOCK_EX)
                subprocess.run(cmd,cwd=source,env=dict(env,SPATEX_WAVEFORMS=str(dest/'waveforms')),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            write(receipt,verify_offset(dest,500,offset,python,full_wave_readback=True))
            print(device,offset,read(receipt)['values'],flush=True)
            subprocess.run([sys.executable,base/'tools/results.py','--model','spatex'],check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('targets','pilot-check','cpu','cuda'))
    action = p.parse_args().action
    if action == 'targets':
        write(evidence/'spatex-figure2-targets.json',published())
    elif action == 'pilot-check':
        outcome = verify_offset(root/'outputs/spatex-figure2-pilot',1,5,root/'env/spatex/bin/python',True)
        write(evidence/'spatex-figure2-pilot.json',outcome)
        print(outcome)
    else:
        measure(action)
