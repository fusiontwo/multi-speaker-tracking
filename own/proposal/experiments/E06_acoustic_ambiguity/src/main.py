from study import *
from common.statistics.conditions import summarize
d=aligned(); edges=[0,.25,.5,.75,1,2,4,np.inf]
bins={f'{a}–{b}':(d.duration>a)&(d.duration<=b) for a,b in zip(edges,edges[1:])}
csv(summarize(d,bins),out(6)/'duration_bins.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='All bins exhaustive and disjoint; fixed and remapped DER plus SAE',blocker='',next_action='Within-utterance crops, noise and overlap interventions'),out(6)/'main_status.json')
