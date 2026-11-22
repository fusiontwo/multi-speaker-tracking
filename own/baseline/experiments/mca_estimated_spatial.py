"""Two predeclared LibriCSS dev conditions: estimated SC prior -> author WPE/GSS/VAD.

Neither global identities nor timing priors come from reference annotations.
This remains the cited spatial predecessor, not MCA's Eq.10 or trained RTM.
"""
from pathlib import Path
import json
import subprocess
import time
from evaluation.io import digest, write_jsonl, read_jsonl


def main():
    root=Path('results/metrics/mca_estimated_spatial_dev')
    root.mkdir(parents=True,exist_ok=False)
    initial=Path('results/metrics/espnet_libricss_sc_dev')
    plan=json.loads((initial/'input_plan.json').read_text())
    # Before examining spatial results: contrast longest-silence zero-overlap
    # with the highest released overlap condition. No outcome-based selection.
    (root/'plan.json').write_text(json.dumps(dict(indices=[0,5],reason='0L and OV40 dev conditions',
        source_plan_sha256=digest(initial/'input_plan.json'),seed=2026,
        conditioning='estimated',author_vad_capacity=8,
        full_MCA_reproduction=False),indent=2))
    predictions=[];costs=[]
    for index in [0,5]:
        item=plan[index];out=root/f'{index:03d}';out.mkdir()
        commands=[];begin=time.perf_counter()
        def run(argv):
            commands.append(argv)
            (out/'commands.json').write_text(json.dumps(commands,indent=2))
            with (out/f'command_{len(commands):02d}.log').open('w') as log:
                subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
        run(['.venv-gpu/bin/python','-m','baselines.mca_dcf_ds.official_spatial',
             '--dataset',item['dataset'],'--session',item['session'],'--recording',item['recording'],
             '--activity',str(initial/f'{index:03d}/prior.json'),'--conditioning','estimated',
             '--end',str(item['duration']),'--output',str(out/'spatial')])
        run(['.venv/bin/python','-m','baselines.mca_dcf_ds.author_vad',
             '--input',str(out/'spatial'),'--output',str(out/'vad')])
        spatial=json.loads((out/'spatial/run.json').read_text())
        vad=json.loads((out/'vad/run.json').read_text())
        init=json.loads((initial/f'{index:03d}/metadata.json').read_text())
        predictions.append(dict(dataset=item['dataset'],session=item['session'],recording=item['recording'],
            baseline='SC_plus_author_spatial_predecessor',status='completed',run_id=str(out),
            model_kind='statistical_without_checkpoint',checkpoint_sha256=None,
            algorithm_sha256=digest('baselines/mca_dcf_ds/author_vad.py'),conditioning='estimated',
            initial_checkpoint_sha256=init['checkpoint_sha256'],
            experiment_profile='Actual estimated x-vector SC prior; original WPE/GSS and MATLAB VAD; not MCA Eq.10 or SI-SSD reclustering',
            cost_scope='Initial CPU SC separately; additional full spatial command wall time includes CUDA startup and posterior IO; no ASR',
            segments=vad['segments']))
        costs.append(dict(session=item['session'],initial_seconds=init['seconds'],
            additional_wall_seconds=time.perf_counter()-begin,
            gpu_compute_seconds=sum(w['seconds'] for w in spatial['windows']),
            postprocess_seconds=vad['seconds'],audio_seconds=item['duration'],
            peak_gpu_memory_bytes=None,FLOPs=None))
        write_jsonl(root/'predictions.jsonl',predictions)
        write_jsonl(root/'costs.jsonl',costs)
        print(json.dumps(costs[-1]),flush=True)
    with (root/'evaluation.log').open('w') as log:
        subprocess.run(['.venv/bin/python','-m','evaluation.run','--predictions',str(root/'predictions.jsonl'),
                        '--output',str(root/'evaluation')],stdout=log,stderr=subprocess.STDOUT,check=True)
    print(json.dumps(read_jsonl(root/'evaluation/metrics.jsonl')),flush=True)


if __name__=='__main__':main()
