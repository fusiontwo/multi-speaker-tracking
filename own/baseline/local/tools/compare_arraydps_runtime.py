"""Compare the pinned README configuration and paper equations on the same raw mixture and RNG seed."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
sys.path.insert(0, str(BASE/'recipes'))
from arraydps_spatial_score import audio, compare, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-original-runtime', action='store_true')
    parser.add_argument('--with-release-gradient', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = ROOT/'data/arraydps/merl-2mix-test/0000'
    manifest = json.loads((data/'manifest.json').read_text())
    ref = np.stack([audio(data,manifest['files'][k]) for k in ('s1','s2')])
    mixture = audio(data,manifest['files']['mix'])
    conditions = dict(paper_gpu='arraydps-table2-primary/0000/trial0', readme_gpu='arraydps-readme-example')
    if args.with_release_gradient:
        conditions['release_gradient_paper_settings'] = 'arraydps-release-gradient-example'
    if args.with_original_runtime:
        conditions['paper_cpu'] = 'arraydps-table2-equations-original-runtime-trial0'
    records, aligned = {}, {}
    for name, subpath in conditions.items():
        folder = ROOT/'outputs'/subpath
        row = json.loads((folder/'recordings.json').read_text())
        assert row['seed']==200400000 and row['steps']==400 and row['channels']==[1,2,3,4]
        assert row['mixture_sha256']==manifest['files']['mix']['sha256']
        with np.load(folder/'reference_channel.npz') as buf:
            images = buf['estimates']
        assert images.shape==ref.shape and hashlib.sha256(images.tobytes()).hexdigest()==row['estimates_sha256']
        images = images.astype('float64')
        metrics = compare(ref,images)
        aligned[name] = images[metrics['estimate_order']]
        snr = float(10*np.log10((mixture@mixture)/np.sum((mixture-images.sum(axis=0))**2)))
        assert abs(snr-row['reconstruction_snr'])<1e-4
        records[name] = dict(receipt_sha256=digest(folder/'recordings.json'), receipt=row,
                             snr_from_saved_waveforms_dB=snr, **metrics)
    assert len({r['receipt']['analysis_pcm_sha256'] for r in records.values()})==1
    if args.with_original_runtime:
        for field in ('guidance','sampler_sha256','sde_sha256','yaml_sha256','iva_rescale','churn','hop_length'):
            assert records['paper_cpu']['receipt'][field]==records['paper_gpu']['receipt'][field]
        assert records['paper_cpu']['receipt']['device']=='cpu'
    comparisons = {}
    for name in conditions.keys()-{'paper_gpu'}:
        left, right = aligned['paper_gpu'], aligned[name]
        comparisons[name] = dict(channel_correlations=[float(np.corrcoef(a,b)[0,1]) for a,b in zip(left,right)],
            relative_rms=[float(np.linalg.norm(a-b)/np.linalg.norm(a)) for a,b in zip(left,right)])
    result = dict(merl_id=manifest['id'], input_manifest_sha256=digest(data/'manifest.json'),
                  metric_reference='Reverberant source images at microphone 1', conditions=records,
                  waveform_comparison_to_paper_gpu=comparisons)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v['metrics'] for k,v in records.items()},flush=True)


if __name__=='__main__':
    main()
