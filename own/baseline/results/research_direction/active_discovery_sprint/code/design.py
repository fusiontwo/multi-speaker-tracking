"""Lock dev rules before the first official-test identity score; retained as an immutable design receipt."""
import argparse
from common import CONFIG,HERE,OUT,digest,read,save

RULEFILES=['config.json','audio_cohort.json','frozen_rules.json','frozen_gate.json','separator_rule.json','shared_gallery_rules.json','gallery_diagnostic_rules.json','witness_rule.json']
SOURCES=['signals','cohort','common','features','inventory','multiview','active','seal_actions','commit_gate','verify_spatial',
         'separator_check','gpu_stream','separator_gate','equal_cost','run_policies','calibrate','shared_gallery','anchored',
         'reference','evaluate','scoring','ownership','controlled_tracks','witness_audit','gallery_diagnostics','design']
COMPARISONS=[
    ['acc_combined','immediate_at_acc'],['acc_acoustic','immediate_acoustic_at_acc'],
    ['acc_combined','acc_acoustic'],['acc_spatial','acc_acoustic'],['defer_combined','acc_at_defer'],
    ['defer_combined','immediate_at_defer'],['defer_combined','defer_acoustic'],
    ['diverse_spatial_voice','diverse_acoustic'],['diverse_acoustic','defer_acoustic'],
    ['defer_combined','mono_immediate'],['immediate','mono_immediate']]

def lock():
    path=OUT/'design_lock.json'
    config_hash=digest(HERE/'config.json')
    assert all(read(p)['implementation']['config.json']==config_hash for p in (OUT/'feature_receipts').glob('*.json'))
    data=dict(parent_commit='1d07e6a41',rules=digest(OUT/'frozen_rules.json'),
          code={str(p.relative_to(HERE)):digest(p) for p in [HERE/'code'/(f+'.py') for f in SOURCES]},
          resources={f:digest(OUT/f) for f in RULEFILES},comparisons=COMPARISONS,
          estimand='Primary is the pooled ratio across 111 meetings outside historical 18. Paired meeting bootstrap (5000, seed 20261123); room bootstrap is a sensitivity. Previous 18 separately.',
          decision='For deferred commitment require fewer confirmed false births AND preserved confirmed NEW, 30 s recall loss <=5 pp and restricted mean delay increase <=5 s. Unresolved births never credited; report uncertainty. For active selection require fewer confirmed wrong births at equal cost without fewer correct births. No-go if unsupported.',
          timeline='First lexicographic extension session with a confirmed duplicate birth on immediate and an auxiliary proposal; first such birth is time origin. Otherwise first extension session.',
          inference='Rule selection uses official dev only. Audio-only provisional and paid decisions, including same-compute comparison, sealed before first official-test scoring. Offline baseline overlay, evaluation-only oracle and additive controlled simulations are separate.',
          exposure='111 meetings extend the 18-meeting policy study. All 129 official evaluation sessions appeared in prior annotated analyses.')
    if path.exists():
        assert read(path)==data,'Existing lock differs; use an isolated output directory for new measurements.'
    else:save(path,data)

def verify():
    x=read(OUT/'design_lock.json')
    assert all(digest(HERE/f)==h for f,h in x['code'].items())
    assert all(digest(OUT/f)==h for f,h in x['resources'].items())

if __name__=='__main__':lock()
