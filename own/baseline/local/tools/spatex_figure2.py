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
        digest=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):
            digest.update(block)
        return digest.hexdigest()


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


def verify_offset(folder, count, offset, python, full_wave_readback=False, scene_dir=scenes):
    result = folder/'spatex_variable'/scene_dir.name
    manifest = read(result/'manifest.json')
    assert manifest['num_samples'] == count and manifest['offsets_deg'] == [offset]
    assert manifest['estimator'] == 'srp_phat' and manifest['signal_metric_scope'] == 'reference_channel_0'
    assert not manifest['use_amp'] and Path(manifest['testset']) == scene_dir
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
    origin_path = folder/'raw-origin.json'
    if origin_path.is_file():
        origin = read(origin_path)
        pilot = read(folder/'raw-resume-pilot.json')
        handoff = read(folder/'raw-resumption.json')
        assert handoff['origin_sha256'] == pilot['origin_sha256'] == sha(origin_path)
        assert handoff['environment'] == pilot['environment'] == origin['python'] == str(python)
        assert origin['source_commit'] == read(base/'locks/sources.json')['spatex']['commit']
        assert origin['checkpoint_sha256'] == checkpoint_hash and Path(origin['testset']) == scene_dir
        assert origin['command_sha256'] == sha(folder/'command.json')
        assert origin['input_receipt_sha256'] == sha(folder.parent/'command.json')
        assert origin['labels_sha256'] == sha(cache)
        assert pilot['actual_batch'] == ['000000', '000001'] and pilot['identical_float32_samples'] > 0
        saved, fresh = handoff['previous_raw'], handoff['new_raw']
        assert len(saved) + len(fresh) == count and set(saved).isdisjoint(fresh) and set(saved) | set(fresh) == ids
        assert set(saved) <= origin['files'].keys()
        for uid in origin['files']:
            assert origin['files'][uid] == recorded['outputs'][uid]['file_sha256']
    for r in items:
        meta = read(scene_dir/'meta'/(r['sample_id']+'.json'))
        assert float(r['doa_offset_deg']) == offset and r['subset'] == scene_dir.name
        assert int(r['n_valid_mics']) == meta['n_valid_mics'] == len(meta['mic_xyz'])
        assert Path(r['checkpoint']) == checkpoint
    if full_wave_readback:
        for uid in ids:
            assert sha(wav/(uid+'.npz')) == recorded['outputs'][uid]['file_sha256']
    valid = [float(r['doa_drift_deg']) for r in items if r['label_valid_estimation']=='True' and r['output_valid_estimation']=='True']
    values = dict(SI_SNRi_dB=statistics.mean(float(r[metrics['SI_SNRi_dB']]) for r in items),
                  DOA_drift_deg=statistics.mean(valid))
    assert int(summary['n_samples']) == count and int(summary['n_valid']) == len(valid)
    assert all(math.isclose(v, float(summary[metrics[k]]), abs_tol=1e-8) for k,v in values.items())
    if scene_dir.name=='3_var_match':
        share = sum(d<=5. for d in valid)/len(valid)
        assert math.isclose(share,float(summary['pres_at_5deg']),abs_tol=1e-12)
        values['Pres_at_5_percent'] = 100*share
    return dict(count=count, valid=len(valid), values=values, per_scene_sha256=sha(result/'per_sample.csv'),
                summary_sha256=sha(result/'summary.csv'), manifest_sha256=sha(result/'manifest.json'),
                output_receipts_sha256=sha(wav/'recordings.json'), label_cache_sha256=sha(cache))


def measured_magnitudes(device, recovered=False):
    folder = directory(device)
    scene_dir = scenes
    if recovered:
        folder = root/'outputs'/f'spatex-recovered-doa-{device}-1_4ch_fixed'
        scene_dir = root/'outputs/spatex-recovered-seed/data/seg_2s/1_4ch_fixed'
    python = root/'env'/('spatex-gpu' if device=='cuda' else 'spatex')/'bin/python'
    done = {}
    for offset in offsets:
        dest = folder/f'offset-{offset:+d}'
        if (dest/'completed.json').is_file():
            raw = verify_offset(dest,500,offset,python,scene_dir=scene_dir)
            assert raw == read(dest/'completed.json')
            assert read(dest/'command.json')['input_manifest_sha256'] == sha(folder/'command.json')
            done[offset] = raw['values']
    result = {}
    for magnitude in (0,5,10,15):
        pair = {v for v in offsets if abs(v)==magnitude}
        if pair <= done.keys():
            result[magnitude] = {k: statistics.mean(done[s][k] for s in pair) for k in metrics}
    return result


def matched_comparison(folder, count):
    scene_dir = scenes.with_name('3_var_match')
    primary = root/'outputs/spatex-doa/spatex_variable/3_var_match'
    second = folder/'offset-+0'
    independent = second/'spatex_variable/3_var_match'
    python = root/'env/spatex-gpu/bin/python'
    proof = verify_offset(second,count,0,python,scene_dir=scene_dir)
    assert proof == read(second/'completed.json')
    settings = [read(p/'manifest.json') for p in (primary,independent)]
    for key in settings[0].keys() | settings[1].keys():
        if key not in ('label_cache','num_samples'):
            assert settings[0][key]==settings[1][key],key
    assert settings[0]['num_samples']==500 and settings[1]['num_samples']==count
    assert settings[0]['label_cache']!=settings[1]['label_cache']
    first_log = root/'logs/spatex-doa.log'
    assert str(root/'env/spatex/lib/python3.8/site-packages/torch/') in first_log.read_text()
    tables = []
    for path in (primary,independent):
        with (path/'per_sample.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        table = {r['sample_id']:r for r in rows}
        assert len(table)==len(rows)
        tables.append(table)
    assert set(tables[0])=={f'{i:06d}' for i in range(500)}
    assert set(tables[1])=={f'{i:06d}' for i in range(count)}
    records = []
    observed = read(second/'waveforms/recordings.json')['outputs']
    for uid,b in sorted(tables[1].items()):
        a = tables[0][uid]
        for key in ('sample_key','true_azim_deg','n_valid_mics','geometry_type','array_rank_xy','doa_error_mode'):
            assert a[key]==b[key],(uid,key)
        record = dict(scene=uid,microphones=int(b['n_valid_mics']),waveform_sha256=observed[uid]['file_sha256'])
        for key in ('label_est_azim_deg','output_est_azim_deg','doa_drift_deg',metrics['SI_SNRi_dB']):
            record[key] = [float(r[key]) if r[key] and math.isfinite(float(r[key])) else None for r in (a,b)]
        records.append(record)
    return dict(count=count, scope='full regenerated matched split' if count==500 else 'one-scene pilot',
                primary_csv_sha256=sha(primary/'per_sample.csv'),independent_csv_sha256=sha(independent/'per_sample.csv'),
                primary_log_sha256=sha(first_log),independent_command_sha256=sha(second/'command.json'),
                input_manifest_sha256=sha(folder/'command.json'),checkpoint_sha256=checkpoint_hash,
                independent=proof['values'],recordings=records)


def measure(device, matched=False, count=500, gpu_lock=None, fraction=None, hosts=(), magnitudes=None,
            recovered_subset=None):
    scene_dir = scenes.with_name('3_var_match') if matched else scenes
    folder = root/'outputs'/'spatex-matched-doa-independent' if matched else directory(device)
    if recovered_subset:
        scene_dir = root/'outputs/spatex-recovered-seed/data/seg_2s'/recovered_subset
        folder = root/'outputs'/f'spatex-recovered-doa-{device}-{recovered_subset}'
    if count<500:
        folder = folder.with_name(folder.name+'-pilot')
    folder.mkdir(exist_ok=True)
    python = root/'env'/('spatex-gpu' if matched or device=='cuda' else 'spatex')/'bin/python'
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    revision = read(base/'locks/sources.json')['spatex']['commit']
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==revision
    subprocess.run(['git','-C',source,'diff','--quiet',revision,'--','src','configs'],check=True)
    assert sha(checkpoint)==checkpoint_hash
    with (folder/'.run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        inputs = {str(p.relative_to(scene_dir)):sha(p) for p in sorted(scene_dir.rglob('*')) if p.is_file()}
        for part in ('mixture','target','enrollment','meta'):
            assert sum(k.startswith(part+'/') for k in inputs)==500
        if recovered_subset:
            fingerprints = read(scene_dir.parents[2]/(recovered_subset+'-500-inputs.json'))['sha256']
            assert len(fingerprints) == 500
            for name, expected in fingerprints.items():
                keys = [f'meta/{name}.json'] + [f'{part}/{name}.wav' for part in ('target','enrollment','mixture')]
                assert [inputs[key] for key in keys] == expected
        identity = dict(python=str(python), source_commit=revision, checkpoint_sha256=checkpoint_hash, files=inputs)
        origin = folder/'command.json'
        if origin.exists():
            assert read(origin)==identity
        else:
            write(origin,identity)
        common = ['--project_root',source,'--testset',scene_dir,'--num_samples',str(count),'--label_cache',folder/'labels.csv',
                  '--device','cuda:0' if device=='cuda' else 'cpu','--n_workers','0','--batch_size',str(min(2,count))]
        if not (folder/'labels.json').is_file():
            label_cmd = [python,'-m','src.training.eval_doa_preservation','--build_label_cache','--output_root',folder,*common]
            if device == 'cuda':
                lease = gpu_lock or root/'large-gpu.lock'
                if lease.resolve() == root/'large-gpu.lock':
                    label_cmd = [sys.executable,base/'recipes/scheduled_gpu.py',*label_cmd]
                label_cmd = ['flock',lease,*label_cmd]
            with (root/'logs'/(folder.name+'-labels.log')).open('a') as log:
                subprocess.run(label_cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        selected_offsets = offsets
        if matched or recovered_subset=='3_var_match' or (count<500 and not magnitudes):
            selected_offsets = (0,)
        for offset in selected_offsets:
            if magnitudes is not None and abs(offset) not in magnitudes:
                continue
            dest = folder/f'offset-{offset:+d}'
            dest.mkdir(exist_ok=True)
            receipt = dest/'completed.json'
            if receipt.is_file():
                assert read(receipt) == verify_offset(dest,count,offset,python,scene_dir=scene_dir)
                if not matched:
                    continue
            else:
                cmd = list(map(str,[python,base/'recipes/spatex_figure2.py','spatex_variable','--offsets',offset,
                                    '--pretrain_path',checkpoint,'--output_root',dest,*common]))
                write(dest/'command.json',dict(command=cmd,source_commit=revision,input_manifest_sha256=sha(origin)))
                lease=gpu_lock or root/'large-gpu.lock'
                run_env=dict(env,SPATEX_WAVEFORMS=str(dest/'waveforms'))
                if (dest/'raw-origin.json').is_file():
                    origin_file=dest/'raw-origin.json'
                    pilot=read(dest/'raw-resume-pilot.json')
                    assert pilot['origin_sha256']==sha(origin_file) and pilot['environment']==str(python)
                    run_env['SPATEX_RAW_RECEIPT']=str(origin_file)
                with (root/'logs'/f'{folder.name}-{offset:+d}.log').open('a') as log, lease.open('a') as gpu:
                    if device=='cuda':
                        fcntl.flock(gpu,fcntl.LOCK_EX)
                        if hosts and any(process_start(pid)!=start for pid,start in hosts):
                            print('Colocated process finished before the next offset.',flush=True)
                            raise SystemExit(os.EX_TEMPFAIL)
                        if lease.resolve()==root/'large-gpu.lock':
                            cmd=[sys.executable,str(base/'recipes/scheduled_gpu.py'),*cmd]
                        if fraction:
                            run_env['SPATEX_CUDA_MEMORY_FRACTION']=str(fraction)
                    subprocess.run(cmd,cwd=source,env=run_env,stdout=log,stderr=subprocess.STDOUT,check=True)
                write(receipt,verify_offset(dest,count,offset,python,full_wave_readback=True,scene_dir=scene_dir))
            if matched:
                write(evidence/(folder.name+'.json'),matched_comparison(folder,count))
            print(device,offset,read(receipt)['values'],flush=True)
            if count==500:
                subprocess.run([sys.executable,base/'tools/results.py','--model','spatex'],check=True)


def process_start(pid):
    try:
        return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:
        return None


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('targets','pilot-check','cpu','cpu-pilot','cuda','cuda-pilot','matched-pilot','matched-independent'))
    p.add_argument('--recovered-subset',choices=('1_4ch_fixed','3_var_match'))
    p.add_argument('--gpu-lock',type=Path)
    p.add_argument('--cuda-memory-fraction',type=float)
    p.add_argument('--while-process',type=int,action='append',default=[])
    p.add_argument('--magnitudes',type=int,nargs='+',choices=(0,5,10,15),
                   help='Evaluate both signs of each selected Figure 2 angle on the selected split.')
    args=p.parse_args()
    action=args.action
    if args.recovered_subset and action not in ('cpu','cpu-pilot','cuda','cuda-pilot'):
        p.error('Reconstructed inputs require an explicit CPU or CUDA evaluation.')
    if action=='cpu-pilot' and not args.recovered_subset:
        p.error('Select reconstructed inputs for a CPU pilot.')
    if (args.gpu_lock or args.while_process or args.cuda_memory_fraction is not None) and action not in ('cuda','cuda-pilot'):
        p.error('GPU scheduling options require cuda or cuda-pilot.')
    if args.cuda_memory_fraction is not None and not 0<args.cuda_memory_fraction<=1:
        p.error('GPU allocator fraction must be positive and at most one.')
    if args.magnitudes and action not in ('cuda','cpu') and not (args.recovered_subset=='1_4ch_fixed' and action in ('cpu-pilot','cuda-pilot')):
        p.error('Select a fixed-array Figure 2 evaluation or a reconstructed fixed-array pilot.')
    hosts=[(pid,process_start(pid)) for pid in args.while_process]
    if any(start is None for _,start in hosts):
        raise SystemExit(os.EX_TEMPFAIL)
    if action == 'targets':
        write(evidence/'spatex-figure2-targets.json',published())
    elif action == 'pilot-check':
        outcome = verify_offset(root/'outputs/spatex-figure2-pilot',1,5,root/'env/spatex/bin/python',True)
        write(evidence/'spatex-figure2-pilot.json',outcome)
        print(outcome)
    elif action.startswith('matched-'):
        measure('cpu',matched=True,count=1 if action=='matched-pilot' else 500)
    else:
        measure(action.split('-')[0],count=2 if action.endswith('-pilot') else 500,
                gpu_lock=args.gpu_lock,fraction=args.cuda_memory_fraction,hosts=hosts,magnitudes=args.magnitudes,
                recovered_subset=args.recovered_subset)
