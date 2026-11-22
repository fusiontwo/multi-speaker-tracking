"""Measure target SNR, interference and late energy on the native matched separation windows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from evaluation.io import digest,read_jsonl
from experiments.notsofar_matched_extractors import OUT as MATCH,MCA
from experiments.figures import plt,save

OUT=Path('results/metrics/notsofar_matched_acoustics')
CUES={'snr_dB':'Target to noise (dB)','sir_dB':'Target to other speech (dB)',
      'early_late_dB':'Early to late target energy (dB)','overlap_ratio':'Active target overlap (%)'}


def ratio(signal,masker):
    power=lambda x:float(np.dot(x,x))
    a,b=power(signal),power(masker)
    return 10*np.log10(a/b) if min(a,b)>0 else None


def main():
    OUT.mkdir(exist_ok=True)
    d=json.loads((MATCH/'summary.json').read_text())
    if digest(MATCH/'sources.jsonl')!=d['sources_sha256']:raise ValueError('Changed source scores')
    scores={(r['crop'],r['slot']):r for r in read_jsonl(MATCH/'sources.jsonl')}
    timings={(r['source'],r['crop_start_sample'],r['slot']):r for r in read_jsonl(MCA/'sources.jsonl')}
    rows=[]
    for item in read_jsonl(MATCH/'manifest.jsonl'):
        metadata=json.loads(Path(item['metadata']).read_text())['columns']
        if digest(item['original_arrays'])!=item['original_sha256']:raise ValueError('Changed native simulation')
        with np.load(item['original_arrays']) as sample:
            def scaled(key):
                return resample_poly(sample[key][:,0].astype(float)/float(metadata[key+'_scale']['values']),1,2,axis=0)
            early=scaled('gt_spk_direct_early_echoes')
            late=scaled('gt_spk_reverb')
            noise=scaled('gt_noise')
            for slot in item['reference_slots']:
                r=scores[item['session'],slot]
                meta=timings[item['source'],item['start'],slot]
                span=slice(meta['score_start']//2+32,meta['score_end']//2-32)
                target=early[span,slot]
                other=np.delete(early[span]+late[span],slot,axis=1).sum(1)
                if len(target)!=r['samples_8k']:raise ValueError('Different SI-SDR evaluation window')
                rows.append(dict(scene=r['scene'],crop=r['crop'],slot=slot,region_samples_8k=len(target),
                    snr_dB=ratio(target,noise[span]),sir_dB=ratio(target,other),early_late_dB=ratio(target,late[span,slot]),
                    overlap_ratio=r['overlap_ratio'],four_gain=r['array_four'],seven_gain=r['array_seven'],
                    seven_minus_four=r['array_seven']-r['array_four'],source_sha256=r['source_sha256']))
    table=pd.DataFrame(rows)
    if len(rows)!=13 or table.scene.nunique()!=3:raise ValueError('Incomplete matched cohort')
    table.to_csv(OUT/'source_conditions.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(6.65,4.35),layout='constrained',sharey=True)
    descriptors=[]
    for ax,(cue,label) in zip(axes.flat,CUES.items()):
        for (scene,part),marker,color in zip(table.groupby('scene'),['o','s','^'],['#007082','#B25A31','#6262A5']):
            x=part[cue]*(100 if cue=='overlap_ratio' else 1)
            ax.scatter(x,part.seven_minus_four,color=color,marker=marker,s=23,label='Scene '+str(sorted(table.scene.unique()).index(scene)+1))
        v=table[[cue,'seven_minus_four']].dropna()
        descriptors.append(dict(condition=cue,valid_targets=len(v),range=[float(v[cue].min()),float(v[cue].max())],
                                descriptive_spearman=float(v.corr(method='spearman').iloc[0,1]) if v[cue].nunique()>1 else None))
        ax.axhline(0,color='.5',ls='--',lw=.8);ax.set_xlabel(label);ax.grid(axis='y',color='.91')
    for ax in axes[:,0]:ax.set_ylabel('7 minus 4 mics\nSI-SDR change (dB)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False)
    save(fig,'notsofar_target_acoustic_conditions','Each marker represents one target in the matched five released NOTSOFAR simulation crops. The vertical axis compares the same 400-step ArrayDPS sampler with seven and four microphones. Positive values favor seven. Energy ratios use the direct/early target reference and the released noise, summed reverberant signals of other speakers, or the target’s late component at microphone zero, measured on the same scored 8 kHz window as SI-SDR. Overlap is the fraction of annotated active target time with at least two active speakers. A scene can contribute multiple correlated targets. No RT60 labels or causal estimates are inferred from these ratios.',table)
    (OUT/'summary.json').write_text(json.dumps(dict(crops=table.crop.nunique(),scenes=table.scene.nunique(),targets=len(table),
        descriptors=descriptors,source=digest(MATCH/'sources.jsonl'),table_sha256=digest(OUT/'source_conditions.csv'),
        source_code=digest(__file__),scope='Exploratory same-target association in three validation scenes, one sampler trial per action. No population interval or causal estimate.'),indent=2)+'\n')


if __name__=='__main__':main()
