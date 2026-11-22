"""Compare separated source images on the same samples, band, identity and reference mic."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.metrics import si_sdr
from experiments.figures import plt,save
from experiments.notsofar_matched_extractors import OUT,MCA

ACTIONS=('array_four','array_seven','mca','spatialnet')
NAMES=('ArrayDPS, 4 mics','ArrayDPS, 7 mics','MCA pilot, 7 mics','SpatialNet, 7 mics')


def full_outputs(folder,pattern,n,rate):
    values=[]
    for i in range(n):
        v,sr=sf.read(folder/pattern.format(i),dtype='float64')
        if sr!=rate or v.ndim!=1 or len(v)!=3*sr or not np.isfinite(v).all():raise ValueError('Unexpected output waveform')
        values.append(resample_poly(v,1,2) if sr==16000 else v)
    return np.stack(values)


def assign(ground,est):
    scores=np.array([[si_sdr(y,x) for x in est] for y in ground])
    left,right=linear_sum_assignment(-scores)
    return {i:(int(j),float(scores[i,j])) for i,j in zip(left,right)}


def draw(tbl):
    fig,ax=plt.subplots(figsize=(6.3,3.15),layout='constrained')
    x=np.ma.masked_invalid(tbl[list(ACTIONS)].to_numpy().T)
    cmap=plt.get_cmap('RdBu').copy();cmap.set_bad('#dddddd')
    vmax=max(1,float(np.ceil(np.nanmax(abs(x.filled(np.nan))))))
    im=ax.pcolormesh(np.arange(x.shape[1]+1),np.arange(x.shape[0]+1),x,cmap=cmap,vmin=-vmax,vmax=vmax,edgecolors='white',linewidth=.45)
    ax.set_yticks(np.arange(len(ACTIONS))+.5,NAMES);ax.invert_yaxis()
    ax.set_xticks(np.arange(len(tbl))+.5,[str(i+1) for i in range(len(tbl))],fontsize=7)
    ax.set_xlabel('Source-image instance, grouped by original crop')
    for i in range(1,len(tbl)):
        if tbl.crop.iat[i]!=tbl.crop.iat[i-1]:ax.axvline(i,color='#333333',linewidth=.9)
    for i in range(len(ACTIONS)):
        for j in range(len(tbl)):
            value=x[i,j]
            if np.ma.is_masked(value):ax.text(j+.5,i+.5,'×',ha='center',va='center',color='#444',fontsize=8)
            elif value>1:ax.text(j+.5,i+.5,'+',ha='center',va='center',color='white' if abs(value)>vmax*.55 else '#252525',fontsize=8)
    fig.colorbar(im,ax=ax,label='SI-SDR change (dB)',shrink=.94).solids.set_rasterized(False)
    save(fig,'notsofar_matched_extractor_sources','Change from raw microphone zero on the same 8 kHz direct/early source image for every method. Black dividers separate five real samples of the released NOTSOFAR simulator, drawn from three validation scenes. A plus denotes gain above 1 dB. A cross denotes a target unassigned by the two-output model. The published 400-step ArrayDPS prior receives active source count, MCA receives oracle activity, and SpatialNet has two outputs after 1,000 local updates. This is a matched supplementary transfer, with distinct degrees of supervision.',tbl)


def main():
    done=json.loads((OUT/'inference_complete.json').read_text())
    if done['protocol_sha256']!=digest(OUT/'protocol.json') or len(done['runs'])!=10:raise ValueError('Missing native inference')
    mca={(r['source'],r['crop_start_sample'],r['slot']):r for r in read_jsonl(MCA/'sources.jsonl')}
    rows=[];resources=[]
    for row in read_jsonl(OUT/'manifest.jsonl'):
        cut=row['session'];d=OUT/cut;ids=row['reference_slots']
        arrays=np.load(row['original_arrays']);cols=json.loads(Path(row['metadata']).read_text())['columns']
        meta=mca[row['source'],row['start'],ids[0]]
        start,end=meta['score_start'],meta['score_end']
        if start%2 or end%2:raise ValueError('Reference boundaries not aligned on 8 kHz clock')
        region=slice(start//2+32,end//2-32)
        raw=resample_poly(arrays['mixture'][:,0]/float(cols['mixture_scale']['values']),1,2)[region]
        truth=resample_poly(arrays['gt_spk_direct_early_echoes'][:,0,:]/float(cols['gt_spk_direct_early_echoes_scale']['values']),1,2,axis=0)[region,ids].T
        learned=full_outputs(d,'spatialnet_{}.wav',2,16000)[:,region]
        sp_receipt=json.loads((d/'spatialnet.json').read_text())
        if [digest(d/f'spatialnet_{i}.wav') for i in range(2)]!=sp_receipt['output_sha256']:raise ValueError('Changed SpatialNet outputs')
        choices={'spatialnet':assign(truth,learned),'mca':{}}
        time_by_action={'spatialnet':sp_receipt['seconds'],'mca':meta['all_three_masks_and_MVDR_wall_seconds']}
        for index,slot in enumerate(ids):
            ypath=MCA/(cut+f'_s{slot}.wav');rr=mca[row['source'],row['start'],slot]
            if digest(ypath)!=rr['output_sha256'] or (rr['score_start'],rr['score_end'])!=(start,end):raise ValueError('Different MCA output')
            y,sr=sf.read(ypath,dtype='float64')
            if sr!=16000 or len(y)!=end-start:raise ValueError('MCA clock mismatch')
            choices['mca'][index]=(slot,si_sdr(truth[index],resample_poly(y,1,2)[32:-32]))
        for subset in ('four','seven'):
            a='array_'+subset;p=d/subset/'run.json';receipt=json.loads(p.read_text())
            if digest(p)!=next(x['sha256'] for x in done['runs'] if (x['session'],x['subset'])==(cut,subset)):raise ValueError('Changed ArrayDPS run')
            estimates=full_outputs(d/subset,'trial0_reference_s{}.wav',len(ids),8000)
            choices[a]=assign(truth,estimates[:,region]);measurement=receipt['measurements'][0]
            time_by_action[a]=measurement['sampling_and_postfilter_seconds']
            resources.append(dict(crop=cut,action=a,seconds=time_by_action[a],command_wall_s=json.loads((d/subset/'command.json').read_text())['wall_seconds'],
                                  peak_bytes=measurement['peak_gpu_memory_bytes'],duration=3,signal_sha256=[digest(d/subset/f'trial0_reference_s{i}.wav') for i in range(len(ids))]))
        for i,slot in enumerate(ids):
            base=si_sdr(truth[i],raw)
            tags=arrays['gt_spk_activity_scores'][2*region.start:2*region.stop]
            valid=(tags!=0).all(axis=1);target=tags[:,slot]==1;active=target & valid
            overlap=np.sum(active & ((tags==1).sum(1)>=2))
            entry=dict(scene=row['source'],crop=cut,start_sample=row['start'],slot=slot,roster=len(ids),samples_8k=len(raw),raw=base,
                       annotated_target_samples=int(active.sum()),overlap_ratio=float(overlap/active.sum()) if active.any() else None,
                       source_sha256=row['original_sha256'])
            for name in ACTIONS:
                stream,value=choices[name].get(i,(None,None))
                entry[name]=None if value is None else value-base
                entry[name+'_stream']=stream
                entry[name+'_shared_seconds']=time_by_action[name]
            rows.append(entry)
    tbl=pd.DataFrame(rows)
    if len(tbl)!=13 or tbl.scene.nunique()!=3 or tbl.crop.nunique()!=5 or tbl.spatialnet.notna().sum()!=10:
        raise ValueError('Unexpected target coverage')
    write_jsonl(OUT/'sources.jsonl',rows);write_jsonl(OUT/'sampler_costs.jsonl',resources)
    stats=[]
    for scope,group in [('all',tbl),('all_systems_emit',tbl[tbl.spatialnet.notna()]),('two_active_sources',tbl[tbl.roster.eq(2)])]:
        for threshold in (0.,1.):
            gains=group[list(ACTIONS)];success=gains.gt(threshold);n=success.sum(axis=1)
            counts=success.sum()
            stats.append(dict(scope=scope,n=len(group),threshold_dB=threshold,available=gains.notna().sum().to_dict(),
                gains_dB=gains.mean().to_dict(),success=counts.to_dict(),unique=success[n==1].sum().to_dict(),
                any=int((n>0).sum()),best=int(counts.max()),none=int(n.eq(0).sum())))
    output=dict(crops=5,scenes=3,targets=13,actions=list(ACTIONS),results=stats,sources_sha256=digest(OUT/'sources.jsonl'),
                cost_sha256=digest(OUT/'sampler_costs.jsonl'),inference_sha256=digest(OUT/'inference_complete.json'),
                analysis_sha256=digest(__file__),scope='Original validation scenes. Fixed microphone-0 reference and common bandwidth, supplied active count for ArrayDPS, supplied per-speaker activity for MCA. Offline optimal one-to-one assignment for blind systems. Different training and inference costs. Accumulated source-image gains are separate from word or speaker discovery.')
    draw(tbl)
    (OUT/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print(stats,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--figure-only',action='store_true')
    if parser.parse_args().figure_only:
        summary=json.loads((OUT/'summary.json').read_text())
        if summary['sources_sha256']!=digest(OUT/'sources.jsonl'):
            raise ValueError('The measured source-image table changed')
        draw(pd.DataFrame(read_jsonl(OUT/'sources.jsonl')))
        (OUT/'figure.json').write_text(json.dumps(dict(renderer=digest(__file__),sources_sha256=summary['sources_sha256'],
            files={ext:digest(Path('results/figures')/('notsofar_matched_extractor_sources.'+ext)) for ext in ['svg','pdf','png']}),indent=2)+'\n')
    else:
        main()
