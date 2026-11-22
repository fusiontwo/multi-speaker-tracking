"""Reference-channel ASR errors with original oracle utterance segmentation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.initial_clustering_analysis import condition
from experiments.spatial_channel_uncertainty import paired_rates
from experiments.figures import plt, save


def main():
    root=Path('results/metrics/libricss_original_asr_test')
    summary=json.loads((root/'summary.json').read_text())
    reuse=json.loads(Path('results/metrics/libricss_source_reuse.json').read_text())
    if summary['utterances']!=4479 or summary['recordings']!=54:
        raise ValueError('All held-out original utterances required')
    gt={r['utterance_id']:r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl')
        if r['dataset']=='libricss' and r['split']=='test'}
    source_ids={u['utterance_id']:u['source_utterance_id']
        for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'
        for u in s['utterances']}
    shared_sources=set(reuse['overlap']['source_utterance_id']['common_ids'])
    records=[]
    for prediction in read_jsonl(root/'predictions.jsonl'):
        g=gt[prediction['manifest_utterance_id']]
        records.append(dict(g,recording='array',baseline_prediction='Original_LibriCSS_BLSTM_raw_channel0',
            prediction_status='oracle_boundary_ASR_scored',channel_subset=[0],
            asr_error=prediction['word_errors']>0,asr_hypothesis=prediction['hypothesis'],
            asr_reference=prediction['reference'],word_errors=prediction['word_errors'],
            reference_words=prediction['reference_words'],WER=prediction['word_errors']/prediction['reference_words'],
            waveform_seconds=prediction['waveform_seconds'],oracle_utterance_boundary=True,
            source_seen_in_dev=source_ids[prediction['manifest_utterance_id']] in shared_sources,
            speaker_identity_evaluated=False,source_sha256=prediction['source_sha256'],condition=condition(g['session'])))
    write_jsonl('results/failure_analysis/libricss_original_raw_asr.jsonl',records)
    data=pd.DataFrame(records);parents=sorted(data.leakage_group.unique())
    grouped=data.groupby('leakage_group')[['word_errors','reference_words']].sum().reindex(parents)
    overall=paired_rates(grouped[['word_errors']],grouped.reference_words)
    strata=[]
    definitions=[('condition',data.condition),
        ('source_seen_in_dev',data.source_seen_in_dev),
        ('overlap_ratio',pd.cut(data.overlap_ratio,[-1e-12,0,.25,.5,.75,1],include_lowest=True)),
        ('utterance_duration',pd.cut(data.duration,[0,1,2,5,10,20,np.inf],include_lowest=True)),
        ('speaker_total_duration',pd.cut(data.speaker_total_speaking_duration,[0,30,60,90,120,np.inf],include_lowest=True))]
    for variable,bins in definitions:
        for label,g in data.groupby(bins,observed=True):
            totals=g.groupby('leakage_group')[['word_errors','reference_words']].sum().reindex(parents,fill_value=0)
            result=paired_rates(totals[['word_errors']],totals.reference_words)
            strata.append(dict(variable=variable,bin=str(label),utterances=len(g),reference_words=int(g.reference_words.sum()),
                word_errors=int(g.word_errors.sum()),parents_with_data=g.leakage_group.nunique(),
                WER=result['value'][0],ci_low=result['ci_low'][0],ci_high=result['ci_high'][0],
                undefined_resamples=result['undefined_zero_denominator_draws']))
    pd.DataFrame(strata).to_csv('results/tables/libricss_original_asr_conditions.csv',index=False)
    result=dict(status='completed_original_raw_ASR_failure_characterization',recordings=54,utterances=len(data),parents=9,
        word_errors=int(data.word_errors.sum()),reference_words=int(data.reference_words.sum()),WER_parent_CI=overall,
        completely_correct_utterances=int((data.word_errors==0).sum()),conditions=strata,
        inference_seconds=summary['asr_provenance']['end_to_end_seconds'],
        utterance_audio_seconds=float(data.waveform_seconds.sum()),
        measured_utterance_RTF=summary['asr_provenance']['end_to_end_seconds']/float(data.waveform_seconds.sum()),
        source_sha256=digest(root/'predictions.jsonl'),analysis_sha256=digest(__file__),
        source_reuse_audit_sha256=digest('results/metrics/libricss_source_reuse.json'),
        limitations=['Original release oracle utterance boundaries; no VAD, speaker estimation or recovery decision is evaluated.',
            'Word errors can exceed reference count; ratios are not clipped.',
            'Nine test parent sessions are bootstrap units; associations are descriptive, not causal.',
            reuse['interpretation'],reuse['uncertainty_limit'],
            'Runtime includes the audit of all33 decoder parameter outputs, though only dev-selected parameters are scored.',
            'CPU ASR overlaps GPU spatial execution; runtime is a recorded workload, not controlled comparative efficiency.',
            'Current libraries/seeded ordering and corrected exact-ID/dev-min reporting differ from the old author container.'])
    (root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    figures=[('condition','libricss_original_asr_overlap_conditions','Released overlap condition',['0L','0S','OV10','OV20','OV30','OV40']),
        ('overlap_ratio','libricss_original_asr_overlap_error','Whole-utterance overlap ratio',None)]
    for variable,name,xlabel,order in figures:
        g=pd.DataFrame([r for r in strata if r['variable']==variable])
        if order:g=g.set_index('bin').loc[order].reset_index()
        fig,ax=plt.subplots(figsize=(5.2,2.8))
        x=np.arange(len(g));y=g.WER.to_numpy()*100
        ax.bar(x,y,color='#0072B2',width=.63,edgecolor='white')
        ax.errorbar(x,y,yerr=np.stack([y-g.ci_low.to_numpy()*100,g.ci_high.to_numpy()*100-y]),
            fmt='none',ecolor='#263238',capsize=3,lw=.9)
        for i,r in enumerate(g.to_dict('records')):
            ax.text(i,100*r['ci_high']+1.5,f"n={r['utterances']}",ha='center',fontsize=7)
        labels=g['bin'].tolist() if order else ['0','(0, .25]','(.25, .5]','(.5, .75]','(.75, 1]']
        if len(labels)!=len(g):raise ValueError('Do not invent empty-bin positions')
        ax.set(xticks=x,xticklabels=labels,xlabel=xlabel,ylabel='Word error rate (%)')
        ax.grid(axis='y',alpha=.16);ax.margins(y=.25);fig.tight_layout()
        save(fig,name,
            'Original LibriCSS 80-dimensional fbank/BLSTM/large-language-model ASR on raw physical channel 0, all 4,479 test oracle-bounded utterances across 54 recordings. Decoder weight 15 and insertion penalty 0.5 were fixed on session 0 before test decoding. Error bars are 95% parent-session bootstrap intervals with all nine test parents and 2,000 draws; n counts utterances. These intervals condition on the released corpus: 430 source utterance IDs and 31 speakers occur in both official dev and test partitions, so unseen-source generalization is not established. Exact ID matching and independent per-setting dev totals correct documented author reporting bugs, while the actual author token scorer independently validates word-error counts. These are raw-input ASR errors, not separation or diarization results. Overlap describes the complete annotated utterance and does not identify a causal mechanism.',g)
    print(json.dumps({k:result[k] for k in ['status','WER_parent_CI','completely_correct_utterances']},indent=2))


if __name__=='__main__':main()
