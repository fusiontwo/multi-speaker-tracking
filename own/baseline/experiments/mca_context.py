"""Measure MC mask and covariance context on identical aligned original source samples."""
from pathlib import Path
import hashlib
import importlib
import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from baselines.mca_dcf_ds.upstream import MCSeparator
from baselines.mca_dcf_ds.author_mvdr import beamform
from evaluation.io import digest,write_jsonl
from evaluation.metrics import si_sdr
from experiments.mca_simulation_spatial_oracle import waveform
from experiments.mca_original_simulation import ROOT as PILOT
from experiments.figures import plt,save

SOURCE=Path('data_external/notsofar_long_context/receipt.json')
OUT=Path('results/metrics/mca_long_context')
CORE=48000
FIRST=((204800-CORE)//(2*256))*256


def mask(z,activity,model):
    tags=activity[torch.arange(z.shape[-1])*256+512]
    with torch.inference_mode():
        result=model(z.permute(0,1,3,2),(tags.T[None]>0).float())
    return result['speech_masks'][0].double().numpy(),result['noise_mask'][0,None].double().numpy()


def ideal(z,early,frontend):
    with torch.inference_mode():
        e=torch.complex(*frontend(torch.from_numpy(early.T.copy())[None],cplx=True))[0].numpy()
    speech=np.abs(e);noise=np.abs(z[0]-e.sum(0));den=speech.sum(0)+noise
    return np.divide(speech,den,out=np.zeros_like(speech,dtype=np.float64),where=den>0),np.divide(noise,den,out=np.zeros_like(noise,dtype=np.float64),where=den>0)[None]


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2);torch.manual_seed(2026)
    model=MCSeparator(channels=7,speakers=3);model.load_state_dict(torch.load(PILOT/'separator.pt',map_location='cpu',weights_only=True)['model']);model.eval()
    stft=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature').STFT(1024,256,window='hann',normalize=True)
    source=json.loads(SOURCE.read_text())['records']
    if len(source)!=12:raise ValueError('All twelve preselected held-out crop records required')
    rows=[];timing=[]
    for r in source:
        if digest(r['arrays'])!=r['arrays_sha256'] or digest(r['metadata'])!=r['metadata_sha256'] or not r['within_quantization_bound']:
            raise ValueError('Changed original source')
        meta=json.loads(Path(r['metadata']).read_text())['columns']
        with np.load(r['arrays']) as a:
            mix=a['mixture'].astype(np.float32)/float(meta['mixture_scale']['values'])
            early=a['gt_spk_direct_early_echoes'][:,0,:].astype(np.float32)/float(meta['gt_spk_direct_early_echoes_scale']['values'])
            tag=torch.from_numpy(a['gt_spk_activity_scores'].copy())
        core=slice(FIRST,FIRST+CORE)
        def forward(signal):
            return torch.complex(*stft(torch.from_numpy(signal.T.copy())[None],cplx=True))
        z=forward(mix);short=forward(mix[core])
        if len(mix)!=204800 or tag.shape[-1]!=3:raise ValueError('Unexpected original context')
        sl=slice(FIRST//256,FIRST//256+short.shape[-1])
        parity=float(torch.abs(z[:,:,:,sl]-short).max())
        if parity>2e-5:raise ValueError(f'Long/short native STFT misalignment {parity}')
        tick=perf_counter();ml=mask(z,tag,model);long_s=perf_counter()-tick
        tick=perf_counter();ms=mask(short,tag[core],model);short_s=perf_counter()-tick
        full=z[0].numpy().astype(np.complex128);small=short[0].numpy().astype(np.complex128)
        il=ideal(full,early,stft);trim=lambda pair:tuple(v[:,:,sl] for v in pair)
        actions={
            'learned_short_short':(small,ms,False),'learned_long_short':(small,trim(ml),False),
            'learned_long_long':(full,ml,True),'reference_short':(small,trim(il),False),'reference_long':(full,il,True)}
        raw=waveform(small[0])
        start=FIRST+1024;stop=start+len(raw)
        if np.max(np.abs(raw-mix[start:stop,0]))>2e-5:raise ValueError('Common score samples differ from the original mix')
        outcomes={}
        for action,(spectrum,(sp,no),is_long) in actions.items():
            tick=perf_counter();post,_=beamform(spectrum,sp,no)
            out=[waveform(v) for v in post]
            if is_long:out=[v[FIRST:FIRST+len(raw)] for v in out]
            outputs=np.stack(out)
            if outputs.shape!=(3,len(raw)):raise ValueError('Misaligned reconstruction')
            outcomes[action]=outputs
            timing.append(dict(source=r['source'],crop=r['start_sample'],action=action,beamforming_iSTFT_s=perf_counter()-tick,
                native_mask_s=long_s if action.startswith('learned_long') else short_s if action.startswith('learned_short') else None,
                stft_parity_max=parity))
        for i in range(3):
            truth=early[start:stop,i];active=int((tag[start:stop,i]>0).sum())
            if not active or np.linalg.norm(truth)<1e-6:continue
            base=si_sdr(truth,raw)
            for action,outs in outcomes.items():
                score=si_sdr(truth,outs[i])
                rows.append(dict(source=r['source'],crop=r['start_sample'],slot=i,first_original_sample=r['start_sample']+start,
                      scored_samples=len(raw),active_samples=active,action=action,raw_dB=base,post_dB=score,gain_dB=score-base,
                      output_float64_sha256=hashlib.sha256(outs[i].astype('<f8',copy=False).tobytes()).hexdigest()))
        print(r['source'],r['start_sample'],'complete',flush=True)
    ledger=OUT/'source_actions.jsonl';write_jsonl(ledger,rows);write_jsonl(OUT/'timing.jsonl',timing)
    t=pd.DataFrame(rows)
    raw=t.pivot(index=['source','crop','slot'],columns='action',values='gain_dB')
    if raw.isna().any().any() or len(t)!=5*len(raw):raise ValueError('Incomplete matched scoring')
    responses=[]
    for lhs,rhs,change in [('learned_long_short','learned_short_short','Learned mask context'),('learned_long_long','learned_long_short','Learned-mask SCM context'),
                            ('reference_long','reference_short','Reference-mask SCM context')]:
        v=(raw[lhs]-raw[rhs]).rename('delta').reset_index();group=v.groupby('source').delta.agg(['sum','size']).to_numpy()
        boots=group[np.random.default_rng(2026).integers(0,len(group),(2000,len(group)))].sum(axis=1)
        low,high=np.quantile(boots[:,0]/boots[:,1],[.025,.975])
        responses.append(dict(change=change,targets=len(v),scenes=len(group),delta_dB=v.delta.mean(),low=low,high=high,positive=int((v.delta>0).sum()),left=lhs,right=rhs))
    table=pd.DataFrame(responses)
    fig,ax=plt.subplots(figsize=(5.8,2.6),layout='constrained')
    for i,row in table.iterrows():
        spread=raw[row['left']]-raw[row['right']]
        means=spread.groupby(level='source').mean().to_numpy()
        ax.scatter(means,i+np.linspace(-.12,.12,len(means)),s=12,color='#a4afb2')
        ax.errorbar(row.delta_dB,i,xerr=[[max(0,row.delta_dB-row.low)],[max(0,row.high-row.delta_dB)]],fmt='D',color='#236078',capsize=3)
    ax.axvline(0,ls=':',color='#525b66');ax.set_yticks(range(len(table)),table.change)
    ax.set_xlabel('Paired change in SI-SDR (dB)');ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    ax.scatter([],[],s=12,color='#a4afb2',label='Scene mean');ax.plot([],[],'D',color='#236078',ms=4,label='Pooled with 95% interval')
    fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncols=2,frameon=False,fontsize=7)
    save(fig,'mca_mask_and_covariance_context','Effect of increasing context from 3 to 12.8 seconds on the same central target samples. The first comparison changes only learned mask context, the second extends the covariance with learned full-context masks, and the third extends the covariance with reference-derived masks. Six independently selected original NOTSOFAR validation scenes supply twelve crops. The seven-channel array, reference microphone and six-update MC weights are fixed. Intervals resample scenes, and activity conditioning uses original target labels.',table)
    summary=dict(scenes=len({r['source'] for r in source}),crops=len(source),targets=len(raw),comparisons=responses,
          mean_gain_dB={k:float(v) for k,v in raw.mean().items()},max_stft_difference=max(r['stft_parity_max'] for r in timing),
          acquisition_sha256=digest(SOURCE),training_weights_sha256=digest(PILOT/'separator.pt'),ledger_sha256=digest(ledger),code_sha256=digest(__file__),
          scope='Same three-slot pilot trained on 3-second crops with reference activity. The 12.8-second action is an input-context transfer. These six held-out original validation scenes provide target samples for a paired mask/SCM test; they do not reproduce the paper-trained 12.8-second MCA.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
