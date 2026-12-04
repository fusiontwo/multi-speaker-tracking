from study import *
from common.statistics.conditions import summarize
d=aligned()
centers=json.loads((SOURCES['Spatial']/'enrollment.json').read_text())
def gap(row):
    c={k:v['representative_deg'] for k,v in centers[row.meeting_id].items()}
    return min(abs((c[row.speaker]-v+180)%360-180) for k,v in c.items() if k!=row.speaker)
g=d.apply(gap,axis=1)
np.testing.assert_allclose(g,d.nearest_enrollment_gap_deg)
edges=[0,5,10,15,20,30,45,60,np.inf]
bins={f'{a}–{b}':(g>=a)&(g<b) for a,b in zip(edges,edges[1:])}
csv(summarize(d,bins),out(5)/'angle_bins.csv')
csv(summarize(d,{f'gap≤{a}':g<=a for a in edges[1:-1]}),out(5)/'thresholds.csv')
csv(summarize(d,{'Linguistic proxy':d.linguistic_ambiguity_proxy,'Spatial ambiguity':d.spatial_ambiguity,'Short':d.short_utterances}),out(0)/'challenging_vs_remaining.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='Circular angular gap and all 902 memberships checked',blocker='',next_action='Controlled geometry simulation'),out(5)/'main_status.json')
