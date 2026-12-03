"""Verify complete matching and produce isolated diagnostic and historical Gate 3 results."""
import math
from statistics import fmean
from shared import *


def historical():
    holds=[read(GATE/f'gate3_hold{i}.json') for i in (1,2,3)]
    first,last=holds[0],holds[-1]
    init=first['curve'][0]['eval']
    norm=last['curve'][-1]['eval']
    switch=last['curve'][-1]['switch']
    return dict(passes=last['passes'],steps=last['optimizer_steps'],loss_first=first['train_loss_per_pass'][0],
                loss_last=last['train_loss_per_pass'][-1],loss_ratio=last['train_loss_per_pass'][-1]/first['train_loss_per_pass'][0],
                original_gain=norm['si_snri'],leakage_init=init['si_snr_int_sum'],leakage_end=norm['si_snr_int_sum'],
                finite_gradients=all(h['grad_norms']['all_finite'] for h in holds),
                normal=16-round(16*norm['frac_closer_to_int1_than_target']),
                switched=round(16*switch['frac_closer_to_int1_than_target']),n=16,original_verdict='NOT PASS')


def stats(rows,a,b):
    margins=[]
    scores={k:[] for k in ('normal_gain','switch_gain','normal_si_snr','switch_si_snr','normal_leakage')}
    hits=[0,0]
    top=[0,0]
    for r in rows:
        ends=[r['cues'][a],r['cues'][b]]
        m=[x['si_snr'][1]-x['si_snr'][0] for x in ends]
        margins.append(m)
        for t,x in enumerate(ends):
            hits[t]+=m[t]>0 if t else m[t]<0
            top[t]+=all(x['si_snr'][t]>v for j,v in enumerate(x['si_snr']) if t!=j)
        for k,v in zip(scores,(ends[0]['si_snri'][0],ends[1]['si_snri'][1],ends[0]['si_snr'][0],ends[1]['si_snr'][1],ends[0]['leakage']),strict=True):
            scores[k].append(v)
    return dict(n=len(rows),joint=sum(a<0<b for a,b in margins),D=fmean(b-a for a,b in margins),
                normal=hits[0],switched=hits[1],normal_best3=top[0],switched_best3=top[1],
                **{k:fmean(v) for k,v in scores.items()})


def paired_contrast(a,b):
    n=a['n']
    delta={k:b[k]-a[k] for k in ('D','joint','normal_gain','switch_gain','normal','switched')}
    criteria=dict(interaction=delta['D']>=3,joint=delta['joint']>=1,normal=4*b['normal']>=3*n,
                  switched_gain=delta['switch_gain']>=1,original_retention=delta['normal_gain']>=-3)
    return dict(delta=delta,criteria=criteria,supportive=all(criteria.values()))


def verify(job):
    meta=read(HERE/'preflight.json')
    train=[read(job/f'train-{arm}'/'done.json') for arm in ('standard','paired')]
    assert train[0]['initial']==train[1]['initial']==meta['common_initial']
    for arm,e in zip(('standard','paired'),train,strict=True):
        assert len(e['updates'])==STEPS and e['presentations']==24 and e['skipped']==0
        assert sha(job/f'train-{arm}'/'endpoint.pt')==e['weights_sha256']
        for j,u in enumerate(e['updates']):
            assert u['targets']==targets(arm,j) and u['adam_step']==2841+j
    for a,b in zip(train[0]['updates'],train[1]['updates'],strict=True):
        assert (a['scene'],a['seed'])==(b['scene'],b['seed'])
        for x,y in zip(a['delivered'],b['delivered'],strict=True):
            assert all(x[k]==y[k] for k in ('mix','enrollment','xyz','mask','cpu_rng','cuda_rng'))
    by={}
    for label in ('85','initial','standard','paired'):
        for split in ('gate','validation'):
            r=read(job/f'eval-{label}-{split}'/'done.json')
            rows=r['rows']
            assert len(rows)==16 and r['weights_sha256']==dict(zip(('85','initial','standard','paired'),
                          (RELEASE,HOLD,train[0]['weights_sha256'],train[1]['weights_sha256'])))[label]
            group=meta['sets'][split]
            for i,(row,orig) in enumerate(zip(rows,group['rows'],strict=True)):
                assert row['scene']==i and row['mix']==orig['mix'] and tuple(row['cues'])==CUES
                donor=(i+group['shuffle_offset'])%16
                assert row['donor']==donor
                for t in range(3):
                    assert row['cues'][str(t)]['cue']==orig['target_paths'][t]['cue']
                for t in range(2):
                    assert row['cues'][f'shuffle{t}']['cue']==group['rows'][donor]['target_paths'][t]['cue']
                assert row['cues']['zero']['cue']==hashlib.sha256(bytes(40*4)).hexdigest()
            sub={split:rows,('known4' if split=='gate' else 'dev4'):rows[:4]}
            if split=='gate':
                sub['gate_other12']=rows[4:]
            for name,lst in sub.items():
                metric={control:stats(lst,c0,c1) for control,c0,c1 in [('requested','0','1'),('zero','zero','zero'),
                                                                       ('shuffle','shuffle0','shuffle1')]}
                metric['third_cue_gain']=fmean(o['cues']['2']['si_snri'][2] for o in lst)
                metric['third_cue_hits']=sum(o['cues']['2']['si_snr'][2]>max(o['cues']['2']['si_snr'][:2]) for o in lst)
                assert metric['zero']['D']==metric['zero']['joint']==0
                by.setdefault(name,{})[label]=metric
    history=historical()
    contrast={k:paired_contrast(v['standard']['requested'],v['paired']['requested']) for k,v in by.items()}
    acoustic={}
    for label,v in by['gate'].items():
        a=v['requested']
        acoustic[label]=dict(gain_ge_3=a['normal_gain']>=3,leakage_vs_random_lower=a['normal_leakage']<history['leakage_init'],
                             normal_ge_12=a['normal']>=12,switched_ge_12=a['switched']>=12)
    loss_and_norms={}
    for arm,e in zip(('standard','paired'),train,strict=True):
        seq=e['updates']
        loss_and_norms[arm]=dict(first_four_update_mean_loss=fmean(u['loss'] for u in seq[:4]),
                                  last_four_update_mean_loss=fmean(u['loss'] for u in seq[-4:]),
                                  finite_preclip_norms=sum(math.isfinite(u['grad_norm']) for u in seq),
                                  updates=len(seq))
    return dict(training_loss_and_norms=loss_and_norms,historical_gate3=history,diagnostic_gate_acoustics=acoustic,scores=by,contrasts=contrast,
                matched_presentations_per_arm=24,updates_per_arm=12,endpoint_forwards=768,initial_state=meta['common_initial'])


def publish(job,error=None):
    events=[json.loads(l) for l in (job/'leases.jsonl').read_text().splitlines()] if (job/'leases.jsonl').exists() else []
    receipts={p.parent.name:read(p) for p in sorted(job.glob('*/done.json'))}
    measured=dict(charged_gpu_seconds=sum(e['charged_seconds'] for e in events if e['event']=='released'),
                  stages=list(receipts),peak_allocated_bytes=max((r['cuda_peak_allocated_bytes'] for r in receipts.values()),default=0),
                  peak_reserved_bytes=max((r['cuda_peak_reserved_bytes'] for r in receipts.values()),default=0),
                  host_max_rss_kib=max((r['max_rss_kib'] for r in receipts.values()),default=0))
    measured['per_stage']={}
    for stage in sorted(p for p in job.iterdir() if p.is_dir()):
        samples=stage/'samples.jsonl'
        obs=[json.loads(l) for l in samples.read_text().splitlines()] if samples.exists() else []
        rec=receipts.get(stage.name,{})
        measured['per_stage'][stage.name]=dict(
            worker_seconds=rec.get('elapsed_seconds'), cuda_peak_allocated_bytes=rec.get('cuda_peak_allocated_bytes'),
            cuda_peak_reserved_bytes=rec.get('cuda_peak_reserved_bytes'),host_max_rss_kib=rec.get('max_rss_kib'),
            device_wide_sampled_peak_used_mib=max((o['total_mib']-o['free_mib'] for o in obs),default=None),
            samples=len(obs),completed_worker_receipt=bool(rec))
    if not error:
        assert len(receipts)==10 and measured['charged_gpu_seconds']<=3000
        data=verify(job)
        dump(job/'comparison.json',data)
        lines=['# Full-duration paired-supervision diagnostic','',
               '| Split and endpoint | n | Original / switched hits | Joint | Original / switched SI-SNRi (dB) | D (dB) |',
               '|---|---:|---:|---:|---:|---:|']
        for split in ('gate','validation','known4','dev4'):
            for label in ('85','initial','standard','paired'):
                a=data['scores'][split][label]['requested']
                lines.append(f"| {split} {label} | {a['n']} | {a['normal']} / {a['switched']} | {a['joint']} | "
                             f"{a['normal_gain']:.2f} / {a['switch_gain']:.2f} | {a['D']:.2f} |")
        v=data['contrasts']['validation']
        lines+=['',f"On 16 independent dev mixtures, paired minus standard gave {v['delta']['joint']:+d} joint handoffs, "
                f"{v['delta']['switch_gain']:+.2f} dB switched SI-SNRi and {v['delta']['normal_gain']:+.2f} dB original SI-SNRi. "
                f"The registered validation composite was {'met' if v['supportive'] else 'unmet'}.",
                '', '| Validation control | Requested joint /16 | Shuffled joint /16 | Zero joint /16 |',
                '|---|---:|---:|---:|']
        for label,q in data['scores']['validation'].items():
            lines.append(f"| {label} | {q['requested']['joint']} | {q['shuffle']['joint']} | {q['zero']['joint']} |")
        lines+=['',f"[Complete control scores, contrasts, and gate comparisons]({job.name}/comparison.json)"]
    else:
        lines=['# Full-duration paired-supervision diagnostic','','**Incomplete**. '+error,
               '',f"Committed stages ({len(receipts)}/10): "+', '.join(receipts)+'.']
    h=historical()
    lines+=['',f"Original 16-scene Gate 3: loss {h['loss_first']:.4f} to {h['loss_last']:.4f} "
            f"(ratio {h['loss_ratio']:.3f}), original SI-SNRi {h['original_gain']:.2f} dB, "
            f"leakage {h['leakage_init']:.2f} to {h['leakage_end']:.2f} dB, finite recorded gradients across "
            f"all three holds, normal {h['normal']}/16 and switched {h['switched']}/16 (required 12/16 each)."]
    dump(job/'resources.json',measured)
    lines+=['',f"Charged GPU time {measured['charged_gpu_seconds']/60:.2f} min of 50 min. "
            f"Highest committed-stage allocated/reserved VRAM {measured['peak_allocated_bytes']/2**30:.2f}/"
            f"{measured['peak_reserved_bytes']/2**30:.2f} GiB.",
            '',"Historical Gate 3 ended NOT PASS (hold3 switch 2/16). This controlled continuation is a separate experiment.",
            '',f"[Lease accounting]({job.name}/leases.jsonl) · [Resources]({job.name}/resources.json) · [Registration](PREREG.md)"]
    put(HERE/'RESULT.md',('\n'.join(lines)+'\n').encode())
