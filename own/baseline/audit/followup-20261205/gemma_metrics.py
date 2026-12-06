"""Summarize the retained answer logits at the first differing target token, and paired generation."""
import json
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
root=here.parents[1]
source=here.parent/'completion-20261203/gemma'
run=root/'.artifacts/outputs/phasecoder-llm-20261202/gemma-runs/fixed-question/training-cuda'
groups=json.loads((source/'counterfactual-roster.json').read_text())['groups']

def read(path):
    return json.loads(path.read_text())

def aggregate():
    progress=read(run/'progress.json')
    summary={'diagnostic_updates':progress['completed'],'global_step':progress['last']['step'],'development':{},'endpoints':{}}
    for path in sorted(run.glob('dev-after-stage-*.json')):
        point=read(path); by_task={}
        for task,examples in groups['val'].items():
            logits=[point['mean_token_logp'][row['id']] for row in examples]
            by_task[task]=dict(n=len(logits),teacher_pairs=sum(v[0][0]>v[0][1] and v[1][1]>v[1][0] for v in logits),
                               ce=mean(-(v[0][0]+v[1][1])/2 for v in logits),
                               mean_logp_margin=mean((v[0][0]-v[0][1]+v[1][1]-v[1][0])/2 for v in logits))
        summary['development'][path.stem]=dict(global_step=point['step'],tasks=by_task)
    for split in ('val','test'):
        summary['endpoints'][split]={}
        final={}
        for task,examples in groups[split].items():
            rows=[]
            for example in examples:
                p=run/(example['id']+'-eval.json')
                if not p.exists():continue
                v=read(p); margins=[]
                for direction,traces in enumerate(v['teacher_forced_answer_logits']):
                    own,other=traces[direction],traces[1-direction]
                    changed=next(i for i,(a,b) in enumerate(zip(own['token_ids'],other['token_ids'])) if a!=b)
                    margins.append(own['correct_logits'][changed]-other['correct_logits'][changed])
                ll=v['mean_token_logp']
                rows.append(dict(id=example['id'],first_different_token_margin=margins,
                                 correct_answer_ce=-(ll[0][0]+ll[1][1])/2,
                                 correct_minus_crossed_mean_logp=(ll[0][0]-ll[0][1]+ll[1][1]-ll[1][0])/2,
                                 teacher=v['teacher'],generation=v['generation'],eos=v['complete_generations']))
            summary['endpoints'][split][task]=rows
            if rows:
                final[task]=dict(pairs=len(rows),ce=mean(r['correct_answer_ce'] for r in rows),
                                 first_different_token_margin=mean(x for r in rows for x in r['first_different_token_margin']),
                                 answer_margin=mean(r['correct_minus_crossed_mean_logp'] for r in rows))
        summary.setdefault('final_teacher_forced',{})[split]=final
    p=here/'gemma-metrics.json';tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(summary,indent=2)+'\n');tmp.replace(p)

if __name__=='__main__':aggregate()
