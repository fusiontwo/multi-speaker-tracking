"""Join archived observations, validate probe denominators, and summarize measured effects."""
import statistics as st
from collections import Counter
from common import *

def mean(seq):
    return st.fmean(seq)

def training():
    state=get_pt(INPUT/'hold3.pt',HOLD)['model_state_dict']
    outputs={}
    all_updates=[]
    for arm in ('standard','paired'):
        r=read(job/f'train-{arm}'/'done.json')
        assert len(r['updates'])==12 and r['presentations']==24 and r['initial']==manifest['common_initial']
        end=get_pt(job/f'train-{arm}'/'endpoint.pt',r['weights_sha256'])['model_state_dict']
        all_updates.append(r['updates'])
        def delta(prefix):
            return sum(float((v.double()-state[k].double()).square().sum()) for k,v in end.items() if k.startswith(prefix))**.5
        outputs[arm]=dict(sweep_loss=[mean(u['loss'] for u in r['updates'][i:i+4]) for i in (0,4,8)],
                         mean_preclip_grad_norm=mean(u['grad_norm'] for u in r['updates']),
                         clipped=sum(u['grad_norm']>cfg['grad_clip_norm'] for u in r['updates']),
                         weights_change_l2={k:delta(k) for k in ('azim_embedding.','mix_blocks.','activity_head.','decoder.')},
                         steps=[u['adam_step'] for u in r['updates']],skips=r['skipped'])
    for a,b in zip(*all_updates):
        for x,y in zip(a['delivered'],b['delivered'],strict=True):
            assert all(x[k]==y[k] for k in ['mix','xyz','mask','enrollment','cpu_rng','cuda_rng'])
    return outputs

def endpoints():
    groups={}
    for split in ('gate','validation'):
        for lbl in ['85','initial','standard','paired']:
            path=job/f'eval-{lbl}-{split}'/'done.json'
            if not path.exists():
                continue
            e=read(path)
            assert len(e['rows'])==16
            out={}
            for key,pair in [('requested',('0','1')),('zero',('zero','zero')),('shuffle',('shuffle0','shuffle1'))]:
                hits=[0,0]
                joint=0
                gains=[[],[]]
                conflict=conf_correct=concordant=con_correct=0
                for i,row in enumerate(e['rows']):
                    m=manifest['sets'][split]['rows'][i]
                    assert row['mix']==m['mix']
                    p=m['power_mic0']
                    correct=[]
                    for t,k in enumerate(pair):
                        v=row['cues'][k]
                        correct.append(v['si_snr'][t]>v['si_snr'][1-t])
                        gains[t].append(v['si_snri'][t])
                        hits[t]+=correct[-1]
                        if p[t]<p[1-t]:
                            conflict+=1
                            conf_correct+=correct[-1]
                        else:
                            concordant+=1
                            con_correct+=correct[-1]
                    joint+=all(correct)
                out[key]=dict(hits=hits,joint=joint,gain=list(map(mean,gains)),by_level=dict(conflict=[conf_correct,conflict],
                              concordant=[con_correct,concordant]),n=16)
            assert out['zero']['joint']==0
            groups[f'{split}/{lbl}']=dict(receipt_sha=sha(path),controls=out)
    return groups

def active_levels():
    # Nonoverlapping 20-ms mic-0 frames. Energy threshold is 30 dB below each source's own maximum.
    out={}
    for split in ('gate','validation'):
        rows=[]
        for i in range(16):
            energy=scene(split,i)['images'][:,0].double().reshape(3,100,160).square().mean(-1)
            active=energy>energy.amax(-1,keepdim=True)*.001
            joint=active[0]&active[1]
            own=[float(e[a].mean()) for e,a in zip(energy,active)]
            together=energy[:,joint].mean(-1).tolist() if joint.any() else None
            rows.append(dict(i=i,active_frames=active.sum(-1).tolist(),both_active=int(joint.sum()),
                       full_power=energy.mean(-1).tolist(),own_active_power=own,both_active_power=together))
        out[split]=dict(rows=rows,own_active_target_louder=sum(r['own_active_power'][0]>r['own_active_power'][1] for r in rows),
                        both_active_target_louder=sum(r['both_active_power'][0]>r['both_active_power'][1] for r in rows if r['both_active_power']),
                        both_active_denom=sum(r['both_active_power'] is not None for r in rows))
    return out

def main():
    geometry=read(OUT/'geometry-regression.json')
    activity=read(OUT/'activity-regression.json')
    assert geometry['patch_sha']==sha(OUT/'preserve-rendered-azimuth.patch') and activity['patch_sha']==sha(OUT/'enrolled-activity.patch')
    stages=read(OUT/'stages.json')
    assert stages['forwards']==16
    stage_means={}
    for name in ('release85','hold3'):
        rows=[r for r in stages['rows'] if r['label']==name]
        assert {(r['split'],r['i']) for r in rows}=={(s,i) for s in ('gate','validation') for i in (0,1)}
        for split in ('gate','validation','both'):
            rs=[r for r in rows if split=='both' or r['split']==split]
            diff=[abs(a-b) for r in rs for cpu,gpu in zip(r['cpu_si_snr'],r['archived_amp_si_snr']) for a,b in zip(cpu,gpu)]
            stage_means[f'{name}/{split}']=dict(n=len(rs),relative_l2={k:mean(r['stages'][k]['rel_l2'] for r in rs) for k in rows[0]['stages']},
                   cosine={k:mean(r['stages'][k]['cosine'] for r in rs) for k in rows[0]['stages']},
                   cpu_amp_max_db=max(diff),
                   pair_winner_agreement=sum((a[0]>a[1])==(b[0]>b[1]) for r in rs for a,b in zip(r['cpu_si_snr'],r['archived_amp_si_snr'])),
                   compared_winners=2*len(rs))
    gradients=read(OUT/'gradients.json')
    grad_means={}
    for name in ('release85','hold3'):
        gs=[r for r in gradients['scene_checkpoints'] if r['label']==name]
        assert len(gs)==2
        rows=[r for s in gs for r in s['rows']]
        matched=[r for r in rows if r['cue']==r['reference']]
        assert len(rows)==8 and len(matched)==4
        grad_means[name]=dict(
            mean_cross_minus_matched=[mean([r['loss'] for r in rows if r['reference']==t and r['cue']!=t])-
                                      mean([r['loss'] for r in matched if r['reference']==t]) for t in (0,1)],
            matched_lower_count=sum(next(r['loss'] for r in g['rows'] if r['reference']==t and r['cue']==t)<
                                    next(r['loss'] for r in g['rows'] if r['reference']==t and r['cue']!=t)
                                    for g in gs for t in (0,1)),
            mean_azimuth_grad_norm=mean(r['azimuth_grad_norm'] for r in matched),
            per_term_mean_azimuth_grad={k:mean(r['terms'][k]['azimuth_param_grad_norm'] for r in matched) for k in matched[0]['terms']},
            per_term_mean_weighted_loss={k:mean(r['terms'][k]['weighted_loss'] for r in matched) for k in matched[0]['terms']},
            matched_gradient_cosines={g['split']:[g['paired_gradient_cos_all'],g['paired_gradient_cos_azimuth']] for g in gs},
            mean_descent_cos_requested_margin=mean(r['total_descent_cos_requested_margin'] for r in matched),
            worst_component_gradient_relative_residual=max(r['component_gradient_relative_residual'] for r in matched))
    data=read(OUT/'levels.json')
    levels={}
    for split in ('gate','validation'):
        rows=[r for r in data['rows'] if r['split']==split]
        assert [r['i'] for r in rows]==list(range(16))
        p=[r['level'] for r in rows]
        ang=[x for r in rows for x in r['placement']['error_deg']]
        levels[split]=dict(n=16,mic0_rank_hist=dict(Counter(r['mic0']['rank0'] for r in p)),
                           active_rank_hist=dict(Counter(r['active']['rank0'] for r in p)),
                           target_louder_pair=sum(r['mic0']['sir01_db']>0 for r in p),
                           mean_active_sir=[mean(r['active'][k] for r in p) for k in ('sir01_db','sir02_db')],
                           active_sir_range=[f(r['active'][k] for r in p for k in ('sir01_db','sir02_db')) for f in (min,max)],
                           mean_aggregate_sir=mean(r['aggregate_sir_db'] for r in p),
                           max_azimuth_error=max(ang),angle_errors=sum(x>1e-8 for x in ang),
                           quantized_angle_errors=sum(sum(r['placement']['encoded_degree_mismatch']) for r in rows),
                           scenes_angle_error=[r['i'] for r in rows if max(r['placement']['error_deg'])>1e-8],
                           target_angle_errors=sum(r['placement']['error_deg'][0]>1e-8 for r in rows),
                           activity_disagreements=sum(r['activity_mismatched_frames'] for r in p),
                           activity_frames=sum(r['activity_frames'] for r in p),
                           scenes_disagreement=sum(r['activity_mismatched_frames']>0 for r in p))
    requests={arm:dict(total=len(rs),requested_louder=sum(r['req_louder'] for r in rs),requested_loudest=sum(r['req_loudest'] for r in rs))
              for arm,rs in data['requests'].items()}
    deps=['gradients.json','stages.json','levels.json','geometry-regression.json','activity-regression.json']
    finish('summary.json',dict(levels=levels,active_levels=active_levels(),requested_levels=requests,stages=stage_means,gradients=grad_means,
                               training=training(),endpoints=endpoints(),inputs={k:sha(OUT/k) for k in deps},
                               worker_resources={k:read(OUT/k)['resources'] for k in deps}))
if __name__=='__main__':
    main()
