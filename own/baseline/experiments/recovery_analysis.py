"""CLI for a future fully measured C/D/E action matrix; no generated outcomes."""
import argparse,json,math
from pathlib import Path
from evaluation.io import read_jsonl,write_jsonl,digest
from .recovery import validate,complementarity,oracle_budget,heuristic_budget,summarize

def main():
 p=argparse.ArgumentParser();p.add_argument('--actions',required=True);p.add_argument('--protocol',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 rows=read_jsonl(a.actions);validate(rows);cfg=json.loads(Path(a.protocol).read_text())
 coverage=complementarity(rows)
 if not rows or coverage['complete_units']!=coverage['total_units']:raise ValueError('Policy comparison requires the same complete measured action set for every candidate')
 required=['fixed_action_selected_on_dev','strong_action_selected_on_dev','budgets_seconds','shared_candidate_feature_seconds','shared_cost_measured','baseline_missed_utterances','seed']
 if any(k not in cfg for k in required) or not cfg['shared_cost_measured']:raise ValueError('Missing frozen selection or measured shared cost')
 shared=cfg['shared_candidate_feature_seconds']
 if not math.isfinite(shared) or shared<0:raise ValueError('Nonfinite/negative shared cost')
 if any(not math.isfinite(b) or b<0 for b in cfg['budgets_seconds']):raise ValueError('Nonfinite/negative total budget')
 missed=len({(r['dataset'],r['session'],r['utterance_id']) for r in rows if not r['baseline_correct']})
 if cfg['baseline_missed_utterances']<missed:raise ValueError('Missed-utterance denominator omits measured candidates')
 for key in ['fixed_action_selected_on_dev','strong_action_selected_on_dev']:
  if cfg[key] not in coverage['actions']:raise ValueError('Selected fixed action is missing from the measured action set')
 reports=[]
 for budget in cfg['budgets_seconds']:
  if budget<shared:
   reports.append(dict(budget_seconds=budget,status='infeasible_shared_candidate_cost'));continue
  available=budget-shared
  for policy in ['fixed','strong','random','channel_quality','confidence','oracle']:
   if policy=='oracle':chosen=oracle_budget(rows,available)
   elif policy in ['fixed','strong']:chosen=heuristic_budget(rows,available,'fixed',action=cfg['fixed_action_selected_on_dev' if policy=='fixed' else 'strong_action_selected_on_dev'])
   else:
    needed={'channel_quality':'channel_quality_score','confidence':'candidate_uncertainty'}.get(policy)
    if needed and any(r.get(needed) is None for r in rows):
     reports.append(dict(policy=policy,budget_seconds=budget,status='missing_inference_time_score'));continue
    chosen=heuristic_budget(rows,available,policy,seed=cfg['seed'])
   row=summarize(chosen,cfg['baseline_missed_utterances']);row.update(policy=policy,budget_seconds=budget,shared_candidate_feature_seconds=shared,total_additional_seconds=shared+row['additional_seconds'],oracle=policy=='oracle',protocol_sha256=digest(a.protocol),status='measured')
   reports.append(row)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);write_jsonl(out/'budget_results.jsonl',reports)
 (out/'complementarity.json').write_text(json.dumps(complementarity(rows),indent=2))
if __name__=='__main__':main()
