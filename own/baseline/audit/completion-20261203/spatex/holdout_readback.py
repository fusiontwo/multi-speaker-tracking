"""Independently summarize the 16 matched held-out scenes from the persisted model outputs."""
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
group=json.loads((HERE.parents[1]/'spatex-full-pair-training/direction/corrected/preflight.json').read_bytes())['groups']['heldout']['rows']
def read(path):
    return json.loads(path.read_bytes())
def observe():
    summary={}
    scores=HERE/'scores.json'
    arms_scored=read(scores) if scores.is_file() else {}
    supplemental=HERE/'paired-ram-verified.json'
    if supplemental.is_file():
        paired=read(supplemental)
        assert paired['endpoint_sha256']==read(HERE/'paired/trained.json')['sha256']
        assert arms_scored.setdefault('paired',paired['scores'])==paired['scores']
    release_file=HERE/'release85-holdout.json'
    fingerprint=None
    if release_file.is_file():
        receipt=read(release_file)
        release=read(HERE.parents[2]/'evidence/inputs/spatex-official-20261202.json')['checkpoint']
        assert release['epoch']==85 and receipt['release']==release['sha256']
        assert receipt['samples']==len(group)==16
        fingerprint=receipt['cache_fingerprint']
        assert len(fingerprint)==128 and fingerprint.endswith(release['sha256'])
        assert arms_scored.setdefault('release85',receipt['scores'])==receipt['scores']
    if not arms_scored:
        return
    for arm,official in arms_scored.items():
        rows=[]
        hashes=[]
        for meta in group:
            path=HERE/arm/f"dev-{meta['i']}.json"
            scene=read(path)
            if arm=='release85' and fingerprint is not None:
                assert scene['fingerprint']==fingerprint
            r=scene['row']
            assert r['mix']==meta['mix'] and r['dataset_index']==meta['i']
            rows.append(r)
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        scopes={}
        for mode,keys in [('requested',('0','1')),('zero',('zero','zero')),('shuffle',('shuffle0','shuffle1'))]:
            arms=[]
            quiet=joint=0
            for requested,key in enumerate(keys):
                outputs=[r['cues'][key] for r in rows]
                hits=[o['si_snr'][requested]>o['si_snr'][1-requested] for o in outputs]
                arms.append(dict(requested_source=requested,preferred_to_other=sum(hits),
                    target_si_snr_db=mean(o['si_snr'][requested] for o in outputs),
                    other_si_snr_db=mean(o['si_snr'][1-requested] for o in outputs),
                    third_si_snr_db=mean(o['si_snr'][2] for o in outputs),
                    target_si_snri_db=mean(o['si_snri'][requested] for o in outputs),
                    activity_bce=mean(o['enrolled_activity_bce'] for o in outputs),
                    activity_correct=sum(o['activity_correct'] for o in outputs),
                    activity_total=sum(o['activity_total'] for o in outputs)))
            for r,m in zip(rows,group,strict=True):
                q=int(m['power'][1]<m['power'][0])
                correct=[r['cues'][key]['si_snr'][t]>r['cues'][key]['si_snr'][1-t] for t,key in enumerate(keys)]
                quiet+=correct[q]
                joint+=all(correct)
            assert [a['preferred_to_other'] for a in arms]==[official[mode]['normal'],official[mode]['switched']]
            assert quiet==official[mode]['quiet'] and joint==official[mode]['joint']
            assert all(abs(arms[t]['target_si_snri_db']-official[mode][k])<1e-8 for t,k in enumerate(('normal_gain','switch_gain')))
            scopes[mode]=dict(arms=arms,quiet=quiet,joint=joint)
        training=HERE/arm/'updates.json'
        grad=[r['directional_microbatch_grad_l2'] for r in read(training)] if training.is_file() else []
        summary[arm]=dict(scenes=len(rows),sha256=hashes,modes=scopes,conditioning_gradient_l2_by_step=grad)
    tmp=HERE/'cpu-comparison.pending'
    tmp.write_text(json.dumps(summary,indent=2)+'\n')
    tmp.replace(HERE/'cpu-comparison.json')
    if {'corrected','release85'} <= arms_scored.keys():
        control=arms_scored['release85']['requested']
        repaired=arms_scored['corrected']['requested']
        prior=arms_scored.get('paired',{}).get('requested')
        criteria={
            'quiet_at_least_12':repaired['quiet']>=12,
            'normal_at_least_12':repaired['normal']>=12,
            'switched_at_least_12':repaired['switched']>=12,
            'joint_at_least_12':repaired['joint']>=12,
            'quiet_exceeds_shuffle_by_four':repaired['quiet']-arms_scored['corrected']['shuffle']['quiet']>=4,
            'two_more_quiet_than_prior':repaired['quiet']-prior['quiet']>=2 if prior else None,
            'switched_gain_improves_one_db':repaired['switch_gain']-prior['switch_gain']>=1 if prior else None,
            'normal_gain_within_three_db':repaired['normal_gain']-prior['normal_gain']>=-3 if prior else None}
        positive=control['quiet']>=12 and control['joint']>=12
        assert all(arms_scored[k]['zero']['joint']==0 for k in ('corrected','release85'))
        outcome='inconclusive'
        if positive and False in criteria.values():
            outcome='failed'
        elif positive and all(v is True for v in criteria.values()):
            outcome='passed'
        receipt=dict(backend='CPU FP32',positive_control=positive,criteria=criteria,
                     corrected_transfer=outcome,prior_paired_available=prior is not None,
                     design_sha256=hashlib.sha256((HERE/'registration.md').read_bytes()).hexdigest(),
                     scene_audit_sha256=hashlib.sha256((HERE/'cpu-comparison.json').read_bytes()).hexdigest())
        dest=HERE/'cpu-transfer.pending'
        dest.write_text(json.dumps(receipt,indent=2)+'\n')
        dest.replace(HERE/'cpu-transfer.json')
if __name__=='__main__':
    observe()
