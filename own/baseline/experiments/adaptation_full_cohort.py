"""MCA Eq10--13 diagnostic using actual saved frequency-mean sufficient statistics.

No TF posterior is reconstructed or invented. The means were computed from the
original float64 masks during inference and their hashes are verified here.
This does not supply missing SI-SSD reclustering, independent RTM or adaptation.
"""
from pathlib import Path
import argparse, datetime, json, time
import numpy as np
from evaluation.io import digest, read_jsonl, write_jsonl
from baselines.mca_dcf_ds.adaptation_prior import sample_times, combine_windows, gate_overlap
from baselines.mca_dcf_ds.session_nsd import binary_segments


def assemble(spatial_folder, nsd_folder, output):
    begin=time.perf_counter()
    sm=json.loads((spatial_folder/'run.json').read_text())
    nm=json.loads((nsd_folder/'summary.json').read_text());pred=nm['prediction']
    entry=sm['entry']['input'];rate=16000
    assert all(entry[k]==pred[k] for k in ['dataset','session','recording'])
    assert sm['speakers']==nm['speakers'] and pred['conditioning']=='estimated'
    output.mkdir(parents=True,exist_ok=False)
    nsd=np.load(nsd_folder/'stitched.npz');edges=sample_times(nsd['boundaries_seconds'],rate)
    windows=[];hashes={}
    for w in sm['windows']:
        path=spatial_folder/w['statistics_path']
        assert digest(path)==w['statistics_sha256'];hashes[str(path)]=digest(path)
        mean=np.load(path)['frequency_mean']
        assert mean.shape==tuple(w['raw_mask_shape'][:2]) and mean.shape[0]==len(sm['speakers'])+1
        assert w['stft_shift']==256 and w['stft_size']==1024 and w['fading_samples_each_side']==768
        start=int(sample_times(w['start'],rate));end=int(sample_times(w['end'],rate))
        # Same frame supports as official_spatial.py: start+(t*256-768)/sr;
        # center adds512samples, then half-hop decision edges add/subtract128.
        centers=start+np.arange(mean.shape[1])*256-768+512
        cell_edges=np.r_[centers-128,centers[-1]+128]
        windows.append(dict(posterior=mean[:-1],cell_edges=cell_edges,start=start,end=end))
    duration=int(sample_times(entry['duration'],rate))
    boundaries,spatial,coverage=combine_windows(windows,duration,edges)
    mid=(boundaries[:-1]+boundaries[1:])/2;supported=(mid>=edges[0])&(mid<edges[-1])
    nsd_at=np.full((len(nm['speakers']),len(mid)),np.nan)
    nsd_at[:,supported]=nsd['activity'][:,np.searchsorted(edges,mid[supported],side='right')-1]
    activity=spatial>.2;overlap=np.zeros(len(mid),bool);clean=np.zeros_like(activity)
    _,overlap[supported],clean[:,supported]=gate_overlap(spatial[:,supported],nsd_at[:,supported])
    np.savez_compressed(output/'priors.npz',boundaries_samples=boundaries,spatial_probability=spatial,
        window_coverage=coverage,nsd_probability=nsd_at,nsd_supported=supported,
        spatial_activity=activity,nsd_overlap=overlap,clean_activity=clean)
    base=dict(dataset=pred['dataset'],session=pred['session'],recording=pred['recording'],
        status='completed',run_id=str(output),conditioning='estimated',checkpoint_sha256=pred['checkpoint_sha256'],
        experiment_profile='Eq10-13 frequency mean and overlap exclusion from actual saved statistics; qualified components, not full MCA/SI-SSD/adaptation training',
        runtime_seconds=time.perf_counter()-begin)
    for name,values in [('frequency_mean',activity),('clean_prior',clean)]:
        write_jsonl(output/f'{name}_predictions.jsonl',[dict(base,baseline=f'MCA_{name}_qualified_component',
            segments=binary_segments(values,sm['speakers'],boundaries/rate))])
    prior=dict(dataset=pred['dataset'],session=pred['session'],recording=pred['recording'],conditioning='estimated',
        segments=binary_segments(clean,sm['speakers'],boundaries/rate),
        provenance=dict(algorithm='Eq10-13 qualified diagnostic, real frequency means',
            source_sha256=digest(output/'priors.npz'),source_path=str(output/'priors.npz')))
    (output/'clean_prior.json').write_text(json.dumps(prior,indent=2))
    result=dict(**base,speakers=sm['speakers'],duration=entry['duration'],
        windows=len(windows),spatial_threshold=.2,nsd_threshold=.5,
        nsd_unobserved_seconds=float(np.diff(boundaries)[~supported].sum()/rate),
        source_hashes=hashes,spatial_metadata_sha256=digest(spatial_folder/'run.json'),
        nsd_output_sha256=digest(nsd_folder/'stitched.npz'),
        code_sha256=digest(__file__),combination_code_sha256=digest('baselines/mca_dcf_ds/adaptation_prior.py'),
        limits='Same explicitly qualified decision-cell alignment and NSD threshold as earlier two-dev diagnostic. Mean before threshold; noise excluded. Unsupported NSD tail excluded. No pseudo-clean waveform synthesis, adaptation or KD has run.')
    (output/'summary.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],required=True)
    a=p.parse_args();root=Path('results/metrics/adaptation_full_cohort')/a.split
    root.mkdir(parents=True,exist_ok=False)
    nsd=Path('results/metrics/nsd_full_cohort')/a.split
    assert json.loads((nsd/'completion.json').read_text())['recordings']==(6 if a.split=='dev' else 54)
    plan=json.loads((nsd/'protocol_lock.json').read_text())['cohort']
    (root/'protocol_lock.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cohort=plan,nsd_protocol_sha256=digest(nsd/'protocol_lock.json'),code_sha256=digest(__file__),
        scope='Full-cohort extension of already defined Eq10-13 diagnostic; not a new learned model'),indent=2))
    for i,item in enumerate(plan):
        result=assemble(Path('results/metrics/estimated_spatial_full')/a.split/f'{i:03d}',nsd/f'{i:03d}/nsd',root/f'{i:03d}')
        print(json.dumps(dict(index=i,session=item['session'],seconds=result['runtime_seconds'])),flush=True)
    for stage in ['frequency_mean','clean_prior']:
        rows=[]
        for i in range(len(plan)):rows.extend(read_jsonl(root/f'{i:03d}/{stage}_predictions.jsonl'))
        write_jsonl(root/f'{stage}_predictions.jsonl',rows)
    (root/'completion.json').write_text(json.dumps(dict(recordings=len(plan),status='completed_actual_frequency_mean_and_overlap_gate',
        protocol_sha256=digest(root/'protocol_lock.json')),indent=2))


if __name__=='__main__':main()
