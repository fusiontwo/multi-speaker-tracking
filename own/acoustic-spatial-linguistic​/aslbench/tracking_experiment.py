"""B3 P/Q and angle-by-voice-similarity comparisons with generated truth.

This is an explicitly synthetic geometry experiment. It cannot replace the
physical distance/room interventions or the measured UMA-16 DoA confusion plot.
"""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from .common import ROOT,SR,dump,sha,progress,model_output_length
from .metrics import diarization,paired_cluster_ci
from .models import AcousticModels
from .session_factorial import activity_schedule,smooth_mask,associate
from .multisource_tracking import render_source,spatial_spectrum,detect_peaks,angle_tracks,beamform_track,spectra,localization_metrics


def make_plan(prior):
    pairs={}
    with (prior/'clean_identity/trials.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['K']==2 and r['repeat'] not in pairs:
                pairs[r['repeat']]=dict(repeat=r['repeat'],speakers=[r['target'],r['competing'][0]],
                    similarity_stratum=r['similarity_stratum'],enrollment_cosine=r['clean_pair_similarity'])
    if len(pairs)!=25:raise RuntimeError('Expected 25 existing, prespecified voice pairings')
    bank=sorted(p.stem for p in (prior/'clean_identity/bank').glob('*.npz'))
    cases=[]
    for rep,pair in sorted(pairs.items()):
        conditions=[('static',a,sir) for a,sir in itertools.product([36,72,108,144,180],[-5,0,5])]
        conditions += [(mode,72,sir) for mode,sir in itertools.product(['moving','crossing'],[-5,0,5])]
        for mode,angle,sir in conditions:
            cases.append(dict(pair, id=f'pair{rep}_{mode}_a{angle}_sir{sir}',N=2,K=2,O=.6,
                angle=angle,SIR=sir,motion=mode,family='angle_similarity',room=rep%2,distance=1.5))
    for rep in range(5):
        selected=pairs[rep]['speakers']+list(np.random.default_rng(20261116+rep).permutation([s for s in bank if s not in pairs[rep]['speakers']])[:8])
        for n,k,mode in itertools.product([4,8,10],[2,3],['moving','crossing']):
            cases.append(dict(id=f'crowd{rep}_N{n}_K{k}_{mode}',repeat=rep,speakers=selected[:n],N=n,K=k,O=.4,
                angle=360/n,SIR=0,motion=mode,family='many_speaker_tracking',room=rep%2,distance=1.5,
                similarity_stratum=None,enrollment_cosine=None))
    return cases


def trajectories(case):
    t=(np.arange(220)+.5)*.1;fraction=np.clip((t-2)/20,0,1)
    if case['N']==2:base=np.array([90-case['angle']/2,90+case['angle']/2])
    else:base=np.arange(case['N'])*360/case['N']
    angles=np.repeat(base[:,None],len(t),axis=1)
    if case['motion']=='moving':angles+=fraction[None,:]*90
    elif case['motion']=='crossing':
        angles[0]=base[0]+(base[1]-base[0])*fraction
        angles[1]=base[1]+(base[0]-base[1])*fraction
        if case['N']>2:angles[2:]+=20*np.sin(fraction[None,:]*np.pi)
    return angles%360


def generate(case,bank,source_cache,positions,dest):
    mask,_=activity_schedule(case['N'],case['K'],case['O'],20261116+case['repeat']);mask=smooth_mask(mask)
    angles=trajectories(case);images=[];reference=[];source_shifts=[];silence=2*SR;propagation=case['distance']/343.
    room,reflection=(([6.,5.,2.7],.35),([8.,6.,3.3],.65))[case['room']]
    for i,speaker in enumerate(case['speakers']):
        dry,spans=source_cache[speaker]
        # Reference activity comes from the isolated source VAD, intersected
        # with imposed turn support. It is never supplied to either pipeline.
        active=np.zeros(20*SR,bool)
        for span in spans:active[max(0,round(span['start']*SR)):min(len(active),round(span['end']*SR))]=True
        support=mask[i]>.5;shift=0
        if not np.any(active&support):
            if not np.any(active):raise RuntimeError('Clean source has no voiced activity')
            shift=int(np.flatnonzero(support)[0]-np.flatnonzero(active)[0])
            dry=np.roll(dry,shift);active=np.roll(active,shift)
        source_shifts.append(shift);active &= support
        waveform=np.pad(dry*mask[i],(silence,0))
        image=render_source(waveform,angles[i],case['distance'],positions,room,reflection)
        images.append(image)
        edges=np.diff(np.r_[False,active,False].astype(int))
        for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            start=2+a/SR+propagation;end=min(22.,2+b/SR+propagation)
            if end>start:reference.append(dict(speaker=str(i),start=start,end=end))
    if len({r['speaker'] for r in reference})!=case['N']:raise RuntimeError('Declared N must equal actually voiced reference identities')
    target=images[0];inter=sum(images[1:]);overlap=(mask[0]>.5)&(np.sum(mask>.5,0)>=2)
    frame_mask=np.pad(overlap,(silence,0))
    ep=float(np.sum(target[frame_mask,0]**2));ip=float(np.sum(inter[frame_mask,0]**2))
    if min(ep,ip)<1e-12:raise RuntimeError('Silent synthetic SIR measurement interval')
    gain=float(np.sqrt(ep*10**(-case['SIR']/10)/ip));mix=target+gain*inter
    measured_sir=float(10*np.log10(ep/np.sum((gain*inter[frame_mask,0])**2)))
    rng=np.random.default_rng(20261116+case['repeat']);noise=rng.normal(size=mix.shape).astype(np.float32)
    noise*=float(np.sqrt(np.mean(mix[silence:,0]**2)/(100*np.mean(noise[:,0]**2))))
    mix+=noise;mix*=.2/max(float(np.max(abs(mix))),1e-12)
    sf.write(dest/'mixture.wav',mix,SR,subtype='FLOAT')
    np.savez_compressed(dest/'reference_trajectories.npz',azimuth=angles,time=(np.arange(220)+.5)*.1)
    record=dict(case,reference=reference,measured_SIR=measured_sir,room_dimensions_m=room,wall_amplitude_coefficient=reflection,
        source_paths=[str(bank/(s+'.npz')) for s in case['speakers']],source_circular_shifts_samples=source_shifts,duration=22.,
        tier='Analytical image-source simulation with nominal sensor coordinates; NOT measured UMA-16 geometry or RIR')
    dump(dest/'case.json',record)
    return mix,record,angles


def summarize(out):
    rows=[];results=[]
    for p in sorted(out.glob('*/result.json')):
        r=json.loads(p.read_text());results.append(r)
        for method,m in r['conditions'].items():
            row={k:r['case'][k] for k in ['id','repeat','family','N','K','O','angle','SIR','motion','room','similarity_stratum','enrollment_cosine']}
            row.update(method=method,**{k:m[k] for k in ['der','miss','confusion','false_alarm','id_switches','seconds','rtf']})
            row.update({k:v for k,v in m.get('localization',{}).items() if not isinstance(v,(dict,list))})
            rows.append(row)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    ci=[]
    for family,motion,method in sorted({(r['family'],r['motion'],r['method']) for r in rows if r['method'].startswith('Q')}):
        subset=[]
        for r in results:
            if r['case']['family']!=family or r['case']['motion']!=motion:continue
            reference='P_known' if method.endswith('_known') else 'P_unknown'
            subset.append(dict(cluster=r['case']['repeat'],delta=r['conditions'][method]['der']-r['conditions'][reference]['der']))
        ci.append(dict(family=family,motion=motion,method=method,metric='DER minus P, pair-cluster mean',**paired_cluster_ci(subset,'delta','cluster')))
    dump(out/'paired_ci.json',ci)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['raw_unknown','P_unknown','Q7_unknown','Q16_unknown']
    fig,axes=plt.subplots(1,4,figsize=(16,4),sharey=True)
    vmax=max(1.,max(r['der'] for r in rows if r['family']=='angle_similarity' and r['motion']=='static' and r['method'] in methods))
    for ax,method in zip(axes,methods):
        values=np.full((5,5),np.nan)
        for bin_index,angle in itertools.product(range(5),[36,72,108,144,180]):
            rr=[r['der'] for r in rows if r['family']=='angle_similarity' and r['motion']=='static' and r['method']==method and r['similarity_stratum']==bin_index and r['angle']==angle]
            if rr:values[bin_index,[36,72,108,144,180].index(angle)]=np.mean(rr)
        plot=ax.imshow(values,origin='lower',vmin=0,vmax=vmax,aspect='auto');ax.set_xticks(range(5),[36,72,108,144,180]);ax.set(title=method,xlabel='Angular spacing (deg)')
    axes[0].set_ylabel('Enrollment similarity quintile (low to high)');fig.colorbar(plot,ax=axes,shrink=.8,label='Mean DER, overlap included')
    fig.suptitle('Fig. 3: synthetic nominal-array angle x voice similarity; 5 pairings/quintile, 3 SIRs')
    for ext in ['png','pdf']:fig.savefig(out/('fig3_synthetic_angle_similarity.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)
    dump(out/'summary.json',dict(cases=len(results),rows=len(rows),paired_contrasts=len(ci),
        limitations=['Synthetic geometry and first-order reflections, not a calibrated physical array.',
            'Source VAD is an automatic clean-source activity reference.',
            'P uses seven supported neural channels; Q7 is the equal-channel comparator and Q16 is an array-size ablation.',
            'Known count is an oracle global clustering constraint, not a known instantaneous source count.',
            'Two simulated rooms assigned by pairing; not a room-disjoint trained-model generalization study.']))


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);prior=Path(args.prior).resolve()
    bank=prior/'clean_identity/bank';plan=make_plan(prior)
    if args.limit:plan=plan[:args.limit]
    geometry=json.loads((ROOT/'data/physical_setup/uma16_nominal_geometry.json').read_text())
    positions=np.array([m['nominal_xyz_m'] for m in geometry['mic_label_positions']])
    dump(out/'protocol.json',dict(expected_cases=len(plan),cases=plan,geometry=positions.tolist(),
        geometry_status='Known simulator geometry in mic-label order; actual PCM-to-mic mapping remains unverified',
        simulator='Direct + six first-order image sources, 343 m/s, inverse distance, quasi-static time-varying fractional delay',
        source_split='Existing disjoint enrollment/query utterances; pairing/similarity strata fixed in prior A1 run',
        snapshots={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('multisource_tracking.py')]},
        source_vad='Silero on isolated clean query before mixing, intersected with imposed support; never inference input',
        source_coverage='If a scheduled identity would be entirely silent, deterministically align its first clean voiced sample with its first support interval; record circular shift; never inspect model outcomes',
        noise='Independent sensor white noise at reference-channel 20 dB SNR; initial 2 seconds noise only',
        P='7ch estimated Conformer masks+MVDR -> ECAPA -> global AHC',
        Q='Blind multi-peak SRP-PHAT -> causal angular tracks -> steered delay-and-sum -> ECAPA -> global AHC',
        Q_controls='Q7 and Q16; spatial track IDs without acoustic association reported separately',
        estimated_peak_rule='At most 3 local maxima, >=18 deg separation, >median+3 MAD and >35% maximum prominence, power >2x calibration-noise power',
        statistics='Paired speaker-combination cluster bootstrap, 2000 fixed-seed replicates',
        measurement_status='All angle/distance/room values in this run are generated, not physically measured'))
    from css.helpers import load_css_model
    from css.css import CssCfg,separate_and_stitch
    models=AcousticModels(asr=False,embedding=True)
    separator=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0/mc')[0].eval()
    source_cache={}
    for speaker in sorted({s for c in plan for s in c['speakers']}):
        x=np.load(bank/(speaker+'.npz'))['query'][:20*SR].astype(np.float32)
        if len(x)!=20*SR:raise RuntimeError('Insufficient query audio')
        x=x/max(float(np.sqrt(np.mean(x*x))),1e-8);source_cache[speaker]=(x,models.vad(x))
    for case in plan:
        dest=out/case['id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():continue
        if (dest/'case.json').exists():
            mix,rate=sf.read(dest/'mixture.wav',dtype='float32');record=json.loads((dest/'case.json').read_text())
            angles=np.load(dest/'reference_trajectories.npz')['azimuth']
            if rate!=SR:raise RuntimeError('Wrong saved mixture rate')
        else:mix,record,angles=generate(case,bank,source_cache,positions,dest)
        hypotheses={};costs={};directions={}
        raw,seconds=associate(models,[mix[:,0]],case['N'])
        for mode,h in raw.items():hypotheses['raw_'+mode]=h;costs['raw_'+mode]=seconds
        t=time.perf_counter();streams,_=separate_and_stitch(mix[None,:,:7],separator,SR,torch.device('cuda'),CssCfg(show_progressbar=False));torch.cuda.synchronize()
        streams=[model_output_length(s,len(mix)) for s in streams];p,cost=associate(models,streams,case['N'])
        p_seconds=time.perf_counter()-t
        spec=np.stack([abs(spectra(s[:,None])[0][:,:,0])**2 for s in streams]);masks=spec/np.maximum(spec.sum(0,keepdims=True),1e-12)
        pdirections={}
        for i,mask in enumerate(masks):
            estimated=spatial_spectrum(mix[:,:7],positions[:7],mask)
            pdirections[str(i)]=estimated['azimuth'][np.argmax(estimated['scores'],axis=1)]
        for mode,h in p.items():hypotheses['P_'+mode]=h;costs['P_'+mode]=p_seconds;directions['P_'+mode]=pdirections
        for channels in [7,16]:
            t=time.perf_counter();estimated=spatial_spectrum(mix[:,:channels],positions[:channels]);peaks=detect_peaks(estimated)
            tracks=angle_tracks(peaks);keys=sorted(tracks)
            track_streams=[beamform_track(mix[:,:channels],positions[:channels],tracks[k]) for k in keys]
            q,_=associate(models,track_streams,case['N']);seconds=time.perf_counter()-t
            tdirections={str(i):tracks[k] for i,k in enumerate(keys)}
            for mode,h in q.items():hypotheses[f'Q{channels}_'+mode]=h;costs[f'Q{channels}_'+mode]=seconds;directions[f'Q{channels}_'+mode]=tdirections
            if channels==16:
                spatial_only=[]
                for i,k in enumerate(keys):
                    for span in models.vad(track_streams[i]):spatial_only.append(dict(span,speaker=k,channel=i))
                hypotheses['Q16_tracks']=spatial_only;costs['Q16_tracks']=seconds;directions['Q16_tracks']=tdirections
            dump(dest/f'Q{channels}_track_observations.json',dict(detections=peaks,track_ids=keys))
        scores={}
        for method,hyp in hypotheses.items():
            score=diarization(record['reference'],hyp,22.)
            if method in directions:score['localization']=localization_metrics(record['reference'],hyp,angles,directions[method],22.,score['mapping'])
            score.update(seconds=costs[method],rtf=costs[method]/22.)
            scores[method]=score
        # Store NaN-free trajectories with explicit missing-frame nulls.
        serialized={method:{k:[float(a) if np.isfinite(a) else None for a in ar] for k,ar in values.items()} for method,values in directions.items()}
        dump(dest/'hypotheses.json',dict(predictions=hypotheses,estimated_trajectories=serialized))
        dump(dest/'result.json',dict(case=case,conditions=scores,reference_status='generated source identity and trajectories; automatic isolated-source VAD'))
        progress('B3_tracking',case=case['id'],event='done')
    completed=sum((out/c['id']/'result.json').exists() for c in plan)
    if completed!=len(plan):raise RuntimeError('Incomplete B3 plan')
    summarize(out)
    dump(out/'completion.json',dict(status='completed',expected=len(plan),completed=completed,physical_measurements_completed=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int)
    run(p.parse_args())
