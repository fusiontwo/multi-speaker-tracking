"""Post-hoc audit of retained posteriors and literal VAD gates; no new inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest


def main():
    root=Path('results/metrics/estimated_spatial_channels');rows=[]
    plan=json.loads((root/'plan.json').read_text())
    for profile in ['channel2','channel4','channel7']:
        base=root/profile if profile!='channel7' else Path('results/metrics/estimated_spatial_full')
        for entry in plan:
            folder=base/entry['split']/f'{entry["index"]:03d}'
            run=json.loads((folder/'run.json').read_text())
            raw_frames=zeroed=gate_frames=positive_gates=0;noise_mass=maximum_speech_mass=0.
            for w in run['windows']:
                path=folder/w['statistics_path'];assert digest(path)==w['statistics_sha256']
                with np.load(path) as data:
                    means=data['frequency_mean'];flags=data['vad_decisions']
                    raw_frames+=means.shape[1]
                    noise_mass+=float(means[-1].sum())
                    maximum_speech_mass+=float(means[:-1].max(0).sum())
                    zeroed+=w['vad_audit']['zeroed_preceding_frames']
                    gate_frames+=flags.shape[0]*flags.shape[1]
                    positive_gates+=int(flags.any(-1).sum())
            with np.load(folder/'activity.npz') as data:
                active=int(data['activity'].sum());output_slots=int(data['activity'].size)
            rows.append(dict(profile=profile,split=entry['split'],session=entry['input']['session'],
                estimated_speakers=len(run['speakers']),raw_window_frames=raw_frames,
                summed_noise_posterior=noise_mass,summed_maximum_speech_posterior=maximum_speech_mass,
                zeroed_preceding_frames=zeroed,prepared_speaker_frames=gate_frames,positive_gate_frames=positive_gates,
                active_output_speaker_frames=active,output_speaker_frames=output_slots,
                run_path=str(folder/'run.json'),run_sha256=digest(folder/'run.json')))
    assert len(rows)==180
    frame=pd.DataFrame(rows);frame.to_csv('results/tables/spatial_channel_posterior_audit.csv',index=False)
    aggregate=[]
    for (split,profile),g in frame.groupby(['split','profile']):
        aggregate.append(dict(split=split,profile=profile,recordings=len(g),
            mean_raw_noise_posterior=float(g.summed_noise_posterior.sum()/g.raw_window_frames.sum()),
            mean_raw_maximum_speech_posterior=float(g.summed_maximum_speech_posterior.sum()/g.raw_window_frames.sum()),
            zeroed_preceding_frame_fraction=float(g.zeroed_preceding_frames.sum()/g.raw_window_frames.sum()),
            positive_VAD_gate_fraction=float(g.positive_gate_frames.sum()/g.prepared_speaker_frames.sum()),
            output_activity_fraction=float(g.active_output_speaker_frames.sum()/g.output_speaker_frames.sum())))
    result=dict(status='completed_posthoc_saved_statistics_audit',recording_actions=len(rows),aggregate=aggregate,
        analysis_sha256=digest(__file__),table_sha256=digest('results/tables/spatial_channel_posterior_audit.csv'),
        definition='Frequency-mean raw posterior mass; fraction of prepared speaker-frames passing either unchanged author frequency-bin VAD gate; final binary activity duty cycle',
        limitations=['Post-hoc audit motivated by the observed two-channel degradation; no threshold retuning',
            'Raw window statistics double-count overlapping context and are not unique audio-time rates',
            'No causal isolation of microphone information, WPE/cACGMM estimation, spectral bin choices or VAD thresholds',
            'Recorded gates determine VAD exactly, but frequency means cannot reconstruct per-frequency posteriors'])
    (root/'posterior_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
