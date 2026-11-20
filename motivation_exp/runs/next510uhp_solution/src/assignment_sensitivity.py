"""Compare fixed/random/exact mapping without changing any reference interval."""
import itertools,json
import numpy as np
from common import R,PROJECT,dump
from speaker_device_assignment_optimizer import merged_by_speaker
from longform_10speaker_player import plan

def union(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    return sum(b-a for a,b in merged)

def main():
    a=json.loads((R/'results/assignment_optimization.json').read_text());segs=json.loads((R/'data/natural_activity_segments.json').read_text());top=json.loads((R/'results/topology.json').read_text())
    branches={s['index']:s['nearest_hub'] for s in top['speakers']};speakers=a['speakers'];rng=np.random.default_rng(51073)
    def cost(mapping):
        return sum(s['end']-s['start'] for s in segs if len({branches[mapping[sp]] for sp in s['speakers']})<len(s['speakers']))
    fixed=dict(zip(speakers,range(10)));random=[cost(dict(zip(speakers,rng.permutation(10)))) for _ in range(1000)]
    rows=json.loads((PROJECT/'datasets/longform_10speaker/utterance_timeline.json').read_text());spans=merged_by_speaker(rows)
    transitions=np.zeros((10,10),int)
    for i,j in itertools.permutations(range(10),2):
        transitions[i,j]=sum(0<=c-b<=.5 for _,b in spans[speakers[i]] for c,_ in spans[speakers[j]])
    sensitivity=[]
    for warmup in [0,2]:
        prof={str(d):dict(acoustic_delay_s=.065,prepare_lead_s=.05,warmup_s=warmup,close_guard_s=.05) for d in range(10)}
        events,check=plan(PROJECT/'datasets/longform_10speaker',prof,a['mapping'],branches)
        sensitivity.append(dict(warmup_s=warmup,events=len(events),reservation_pairs=len(check['reservation_conflicts']),
             resource_conflict_union_s=union([(r['start'],r['end']) for r in check['reservation_conflicts']]),
             caveat='Original audio-optimal assignment; not an assertion of global optimality for startup occupancy.'))
    result=dict(seed=51073,fixed_conflict_union_s=cost(fixed),random_mapping_count=1000,
                random_conflict_union_s=dict(min=min(random),median=float(np.median(random)),max=max(random)),
                exact_audio_optimum_s=a['best_union_objective']['conflict_union_s'],short_transition_max_gap_s=.5,
                short_transition_count_matrix=transitions.tolist(),lifecycle_sensitivity=sensitivity)
    dump(R/'results/assignment_sensitivity.json',result);print(result,flush=True)

if __name__=='__main__':main()
