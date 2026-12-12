from local import *
from report import stats,historical
from statistics import mean

def score(rows,source):
    assert len(rows)==len(source)==16
    result={}
    for control,c0,c1 in [('requested','0','1'),('zero','zero','zero'),('shuffle','shuffle0','shuffle1')]:
        scored=stats(rows,c0,c1)
        quiet=top=ties=0
        margins=[]
        for r,m in zip(rows,source,strict=True):
            assert r['dataset_index']==m['i'] and r['mix']==m['mix']
            target=int(m['power'][1]<m['power'][0])
            v=r['cues'][(c0,c1)[target]]['si_snr']
            delta=v[target]-v[1-target]
            quiet+=delta>0
            ties+=delta==0
            top+=v[target]>max(x for j,x in enumerate(v) if j!=target)
            margins.append(delta)
        scored.update(quiet=quiet,quiet_ties=ties,quiet_best3=top,quiet_margin_db=mean(margins))
        result[control]=scored
    assert result['zero']['joint']==0
    return result

def publish(run,error=None):
    import json
    events=[json.loads(x) for x in (run/'leases.jsonl').read_text().splitlines()] if (run/'leases.jsonl').exists() else []
    stages={p.parent.name:read(p) for p in run.glob('*/done.json')}
    resources={}
    for p in run.iterdir():
        if not p.is_dir():
            continue
        r=stages.get(p.name,{})
        samples=p/'samples.jsonl'
        obs=[json.loads(x) for x in samples.read_text().splitlines()] if samples.exists() else []
        resources[p.name]=dict(worker_s=r.get('elapsed_seconds'),max_rss_kib=r.get('max_rss_kib'),
            peak_allocated=r.get('cuda_peak_allocated_bytes'),peak_reserved=r.get('cuda_peak_reserved_bytes'),
            device_wide_sampled_peak_mib=max((x['total_mib']-x['free_mib'] for x in obs),default=None))
    seconds=sum(e['charged_seconds'] for e in events if e['event']=='released')
    dump(run/'resources.json',dict(lease_seconds=seconds,stages=resources))
    h=historical()
    lines=['# Corrected paired Gate 3 diagnostic','']
    if error:
        lines+=['Incomplete. '+error,'']
    else:
        assert len(stages)==5 and seconds<=600
        meta=read(BASE/'preflight.json')
        results={}
        tr=stages['train-corrected']
        assert tr['matched_parent_presentations']==24 and tr['skipped']==0 and len(tr['updates'])==12
        assert sha(run/'train-corrected/endpoint.pt')==tr['weights_sha256']
        for stage,r in stages.items():
            if stage.startswith('eval-'):
                _,label,split=stage.split('-')
                assert r['patched_sha']==meta['patched_sha'] and r['weights_sha256']=={'release85':RELEASE,
                          'paired':read(ORIG/'train-paired/done.json')['weights_sha256'],'corrected':tr['weights_sha256']}[label]
                results[stage]=score(r['rows'],meta['groups'][split]['rows'])
        ctrl=results['eval-release85-heldout']['requested']
        old=results['eval-paired-heldout']['requested']
        new=results['eval-corrected-heldout']['requested']
        gate=results['eval-corrected-gate']['requested']
        sanity=ctrl['quiet']>=12 and ctrl['joint']>=12
        criteria=dict(quiet=new['quiet']>=12,quiet_delta=new['quiet']-old['quiet']>=2,normal=new['normal']>=12,
                      switched=new['switched']>=12,joint=new['joint']>=12,switch_gain=new['switch_gain']-old['switch_gain']>=1,
                      original_retention=new['normal_gain']-old['normal_gain']>=-3,
                      shuffle=new['quiet']-results['eval-corrected-heldout']['shuffle']['quiet']>=4)
        dump(run/'comparison.json',dict(endpoints=results,positive_control=sanity,criteria=criteria,
             supportive=sanity and all(criteria.values()),original_gate3=h,corrected_gate_acoustics=dict(
             normal_ge_12=gate['normal']>=12,switched_ge_12=gate['switched']>=12,gain_ge_3=gate['normal_gain']>=3,
             reduced_leakage=gate['normal_leakage']<h['leakage_init']),train_loss=[u['loss'] for u in tr['updates']],
             finite_preclip_grad_norm=[u['grad_norm'] for u in tr['updates']]))
        lines+=['| Endpoint | Quiet /16 | Joint /16 | Original /16 | Switched /16 | Original / switched SI-SNRi (dB) |',
                '|---|---:|---:|---:|---:|---:|']
        for label,r in [('release85 held-out',ctrl),('prior paired held-out',old),('corrected held-out',new),('corrected gate',gate)]:
            lines.append(f"| {label} | {r['quiet']} | {r['joint']} | {r['normal']} | {r['switched']} | {r['normal_gain']:.2f} / {r['switch_gain']:.2f} |")
        lines+=['',f"Release control passed = {sanity}. Registered corrected transfer criteria passed = {all(criteria.values())}.",
                '',f'[All endpoint and control scores]({run.name}/comparison.json)']
    lines+=['',f'Charged GPU time {seconds:.1f} s. The historical Gate 3 switch result was 2/16. This run ends at the diagnostic gate.']
    put(BASE/'RESULT.md',('\n'.join(lines)+'\n').encode())
