"""Recompute Figure 2 signal and direction metrics from captured waveforms and original inputs."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import numpy as np
import torch

from spatex_figure2 import directory, evidence, read, root, scenes, sha, source, subset, write

sys.path.insert(0, str(source))
from src.helpers.utils import scale_invariant_signal_noise_ratio
from src.training.dataset import SavedTSETestset
from src.training.eval_doa_preservation import _estimator_kwargs, estimate_doa_srp_phat, geometry_aware_error_deg


def paired_changes(magnitude):
    suffixes = {0:'zero', -magnitude:f'-{magnitude}', magnitude:f'+{magnitude}'}
    reports = {offset:evidence/f'spatex-figure2-cuda-{suffix}-wave-scores.json' for offset,suffix in suffixes.items()}
    if not all(path.is_file() for path in reports.values()):
        return
    audited = {offset:read(path) for offset,path in reports.items()}
    assert len({r['original_input_manifest_sha256'] for r in audited.values()}) == 1
    targets = read(evidence/'spatex-figure2-targets.json')['magnitudes']['variable-array']
    rows = {a:{r['scene']:r for r in audit['per_scene']} for a,audit in audited.items()}
    assert len(rows[0]) == 500 and rows[0].keys() == rows[-magnitude].keys() == rows[magnitude].keys()
    metrics = {}
    for key, field in [('SI_SNRi_dB','reference_scale_invariant_signal_noise_ratio_i'),('DOA_drift_deg','doa_drift_deg')]:
        changes = []
        for uid,zero in rows[0].items():
            signed = [rows[offset][uid] for offset in (-magnitude,magnitude)]
            assert all(r['raw_inputs_sha256'] == zero['raw_inputs_sha256'] and
                       r['geometry_sha256'] == zero['geometry_sha256'] for r in signed)
            changes.append(statistics.mean(r['values'][field] for r in signed) - zero['values'][field])
        observed = statistics.mean(changes)
        native = statistics.mean(audited[s]['metrics'][key]['native_mean'] for s in (-magnitude,magnitude))
        native -= audited[0]['metrics'][key]['native_mean']
        assert math.isclose(native, observed, abs_tol=1e-5)
        published = targets[str(magnitude)][key] - targets['0'][key]
        metrics[key] = dict(recomputed_change=observed,native_change=native,published_change=published,
                            native_minus_published_change=native-published,median_scene_change=statistics.median(changes),
                            scenes_increased=sum(v>0 for v in changes),scenes_decreased=sum(v<0 for v in changes))
    write(evidence/f'spatex-figure2-{magnitude}-paired-changes.json',
          dict(magnitude_deg=magnitude,scenes=500,metrics=metrics,
               waveform_audits_sha256={str(k):sha(v) for k,v in reports.items()}))


def recompute(folder, manifest, row, inputs, capture, csv_sha, check_pilot):
    uid = row['sample_id']
    wave = folder/'waveforms'/(uid+'.npz')
    assert sha(wave) == capture['file_sha256']
    with np.load(wave, allow_pickle=False) as packed:
        pcm = packed['output']
        assert list(pcm.shape) == capture['shape'] == [8,16000] and pcm.dtype == np.float32
        assert hashlib.sha256(pcm.tobytes()).hexdigest() == capture['pcm_float32_sha256']
        np.testing.assert_array_equal(packed['mic_mask'], inputs['mic_mask'].numpy())
    assert inputs['metadata']['sample_id'] == uid and inputs['mic_mask'].sum().item() == 4
    output = torch.from_numpy(pcm)
    target = inputs['target']
    xyz, mask = inputs['mic_xyz'], inputs['mic_mask']
    native_settings = _estimator_kwargs(SimpleNamespace(**manifest))
    azimuths = []
    for signal in (target, output):
        estimate = estimate_doa_srp_phat(signal, xyz, mic_mask=mask, activity_audio=target, **native_settings)
        assert estimate['valid_estimation']
        azimuths.append(estimate['est_azim_deg'])
    drift, _ = geometry_aware_error_deg(azimuths[1], azimuths[0], xyz, mask)
    def reference_score(signal):
        return scale_invariant_signal_noise_ratio(signal[None,:1], target[None,:1]).item()
    values = dict(label_est_azim_deg=azimuths[0], output_est_azim_deg=azimuths[1], doa_drift_deg=drift,
                  reference_scale_invariant_signal_noise_ratio_i=reference_score(output)-reference_score(inputs['mixture']))
    differences={key:value-float(row[key]) for key,value in values.items()}
    if check_pilot:
        assert all(math.isfinite(delta) and abs(delta)<=1e-5 for delta in differences.values()), differences
    inputs_sha = {k: sha(scenes/k/(uid+'.wav')) for k in ('target','mixture')}
    return dict(scene=uid, device='cpu', scorer_python=sys.executable, torch=torch.__version__,
                  raw_inputs_sha256=inputs_sha, geometry_sha256=sha(scenes/'meta'/(uid+'.json')),
                  captured_waveform=capture, values=values, official_csv_sha256=csv_sha)


def main(gpu,full_offset):
    full = full_offset is not None
    if full:
        folder, count, angle = directory('cuda')/f'offset-{full_offset:+d}', 500, full_offset
    elif gpu:
        folder, count, angle = directory('cuda-pilot')/'offset-+0', 2, 0
    else:
        folder, count, angle = directory('pilot'), 1, 5
    scored = folder/'spatex_variable'/subset
    manifest = read(scored/'manifest.json')
    assert manifest['num_samples']==count and manifest['offsets_deg']==[angle]
    with (scored/'per_sample.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    dataset = SavedTSETestset(scenes, num_samples=count, max_n_mics=8)
    assert len(rows)==len(dataset)==count
    recorded=read(folder/'waveforms/recordings.json')
    csv_sha=sha(scored/'per_sample.csv')
    records=[recompute(folder,manifest,row,dataset[i],recorded['outputs'][row['sample_id']],csv_sha,not full)
             for i,row in enumerate(rows)]
    if full:
        assert recorded['python']==str(root/'env/spatex-gpu/bin/python')
        assert Path(sys.executable).parent.parent.resolve()==(root/'env/spatex').resolve()
        proof=read(folder/'completed.json')
        assert proof['count']==proof['valid']==len(records)==500
        assert proof['per_scene_sha256']==csv_sha and proof['output_receipts_sha256']==sha(folder/'waveforms/recordings.json')
        inputs=read(folder.parent/'command.json')['files']
        for record in records:
            uid=record['scene']
            for role,digest in record['raw_inputs_sha256'].items():
                assert inputs[f'{role}/{uid}.wav']==digest
            assert inputs[f'meta/{uid}.json']==record['geometry_sha256']
        summary={}
        for key,native_key in [('reference_scale_invariant_signal_noise_ratio_i','SI_SNRi_dB'),('doa_drift_deg','DOA_drift_deg')]:
            deltas=[r['values'][key]-float(row[key]) for r,row in zip(records,rows)]
            assert all(math.isfinite(delta) for delta in deltas)
            summary[native_key]=dict(recomputed_mean=statistics.mean(r['values'][key] for r in records),
                                     native_mean=proof['values'][native_key],maximum_absolute_scene_difference=max(map(abs,deltas)))
        result=dict(scope='Raw GPU inference outputs rescored in the CPU installation',recordings=count,
                    scorer_python=sys.executable,metrics=summary,waveform_receipt_sha256=sha(folder/'waveforms/recordings.json'),
                    original_input_manifest_sha256=sha(folder.parent/'command.json'),per_scene=records)
        suffix = 'zero' if angle == 0 else f'{angle:+d}'
        if angle:
            result['offset_deg'] = angle
        name=f'spatex-figure2-cuda-{suffix}-wave-scores.json'
    elif gpu:
        assert recorded['python']==str(root/'env/spatex-gpu/bin/python')
        csv_path=root/'outputs/spatex-gpu-regenerated/per_scene/seg_2s'/subset/'spatex_variable/per_sample.csv'
        with csv_path.open() as stream:
            reference={r['sample_id']:r for r in csv.DictReader(stream)}
        metric='reference_scale_invariant_signal_noise_ratio_i'
        for record in records:
            ref=float(reference[record['scene']][metric])
            record['Table3_GPU_SI_SNRi_dB']=ref
            record['Figure2_minus_Table3_SI_SNRi_dB']=record['values'][metric]-ref
        result=dict(scenes=records,cuda=recorded['cuda'],table3_csv_sha256=sha(csv_path),
                    receipt_sha256=sha(folder/'completed.json'))
        name='spatex-figure2-cuda-pilot-wave.json'
    else:
        result,=records
        name='spatex-figure2-pilot-wave.json'
    write(evidence/name,result)
    if full and angle:
        paired_changes(abs(angle))
    print(result['metrics'] if full else [r['values'] for r in records])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    options=parser.add_mutually_exclusive_group()
    options.add_argument('--cuda-pilot',action='store_true')
    options.add_argument('--cuda-zero-full',dest='full_offset',action='store_const',const=0)
    options.add_argument('--cuda-offset',dest='full_offset',type=int,choices=(-15,-10,-5,0,5,10,15))
    args=parser.parse_args()
    main(args.cuda_pilot,args.full_offset)
