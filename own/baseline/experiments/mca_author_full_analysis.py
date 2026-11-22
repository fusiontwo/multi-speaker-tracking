"""Evaluate a literal author statistical component with explicit oracle priors.

This is pipeline validation. GT masks/IDs supplied to cACGMM prohibit treating
the resulting scores as a trained MCA benchmark or speaker discovery evidence.
"""
from pathlib import Path
import json
import subprocess
from evaluation.io import digest,read_jsonl,write_jsonl


def main():
    folder=Path('results/metrics/mca_author_full_spatial')
    out=Path('results/metrics/mca_author_full_vad')
    if not out.exists():
        command=['.venv/bin/python','-m','baselines.mca_dcf_ds.author_vad',
                 '--input',str(folder),'--output',str(out)]
        with Path('results/logs/mca_author_full_vad.log').open('w') as log:
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        (out/'command.json').write_text(json.dumps(command,indent=2))
    result=json.loads((out/'run.json').read_text())
    source=json.loads((folder/'run.json').read_text())
    pred=dict(dataset=result['dataset'],session=result['session'],recording=result['recording'],
        baseline='author_predecessor_spatial_oracle_component',status='completed',run_id=out.name,
        checkpoint_sha256=None,model_kind='statistical_without_checkpoint',algorithm_sha256=digest('baselines/mca_dcf_ds/author_vad.py'),
        conditioning=result['conditioning'],experiment_profile='Author WPE+GSS with oracle global speaker activity, then literal MATLAB postprocessor; not MCA Eq10 or complete SI-SSD',
        cost_scope='Per-window GPU processing and CPU postprocess including mask I/O recorded separately; no learned candidate generation or end-to-end peak memory',
        segments=result['segments'],posterior_run_sha256=digest(folder/'run.json'),
        postprocessor_run_sha256=digest(out/'run.json'))
    write_jsonl(out/'predictions.jsonl',[pred])
    cmd=['.venv/bin/python','-m','evaluation.run','--predictions',str(out/'predictions.jsonl'),'--output',str(out/'evaluation')]
    with (out/'evaluation.log').open('w') as log:
        subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    summary=dict(status='completed_component_integration_not_MCA_benchmark',
        windows=len(source['windows']),audio_seconds=source['windows'][-1]['end']-source['windows'][0]['start'],
        input_speaker_count=len(source['speakers']),speaker_count_inferred=False,
        gpu_window_processing_seconds=sum(w['seconds'] for w in source['windows']),
        cpu_postprocessing_seconds=result['seconds'],activity_frames=result['activity_frames'],
        metrics=read_jsonl(out/'evaluation/metrics.jsonl'),
        utterance_records=len(read_jsonl(out/'evaluation/utterances.jsonl')),
        constraints=result['deviations_from_MCA_paper'],
        interpretation='Oracle-initialized predecessor pipeline diagnostic; no claims about seven target models or unknown-speaker counting')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
