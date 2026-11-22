"""All short two-utterance overlap components in LibriCSS DEV, fixed lexicographic list.
This is a restricted oracle-count pilot, not full continuous separation evaluation.
"""
import json,subprocess,sys,time,argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-root',default='results/metrics/arraydps_overlap_v2')
    parser.add_argument('--recipe',choices=['official_code','paper_hyperparameter_ablation','paper_c2_qualified','independent_guidance_ablation'],default='official_code');args=parser.parse_args()
    cases=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text());results=[]
    for i,c in enumerate(cases):
        out=Path(args.output_root)/f'case_{i:02d}';out.mkdir(parents=True,exist_ok=True)
        cmd=['.venv-gpu/bin/python','-m','baselines.arraydps.run','--dataset','libricss','--session',c['session'],'--recording','array','--start',str(c['start']),'--duration',str(c['duration']),'--channels','0','1','2','--speakers','2','--speaker-count-source','oracle','--recipe',args.recipe,'--output',str(out)]
        start=time.perf_counter()
        if (out/'run.json').exists():
            previous=json.loads((out/'run.json').read_text())
            if previous['recipe']!=args.recipe or json.loads((out/'input_case.json').read_text())!=c:
                raise ValueError('Existing run differs from requested recipe or case; choose a new output root')
            code=0
        else:
            (out/'input_case.json').write_text(json.dumps(c,indent=2));(out/'command.json').write_text(json.dumps(cmd))
            with (out/'execution.log').open('w') as f:code=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
        results.append(dict(case=i,returncode=code,wall_seconds=time.perf_counter()-start,output=str(out)))
        (Path(args.output_root)/'batch_status.json').write_text(json.dumps(results,indent=2));print(results[-1],flush=True)
        if code:raise RuntimeError(f'Case {i} failed; inspect execution.log')
if __name__=='__main__':main()
