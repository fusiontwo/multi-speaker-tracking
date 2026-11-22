"""Measured, development-only single-mechanism ArrayDPS intervention.

The experiment was chosen after the three-profile pilot. It is not held-out
confirmation. Preserve every case and the independent normalization profile's
explicit shared clipping attenuation; do not silently call it full C.2.
"""
from pathlib import Path
import dataclasses
import json
import numpy as np
import pandas as pd
from meeteval.wer.wer.orc import orc_word_error_rate
from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.recovery_pilot_analysis import phrase_matches
from experiments.figures import plt, save

PROFILES = {
    'control': ('arraydps_paper_parameters', 'paper_hyperparameter_ablation'),
    'independent': ('arraydps_independent_guidance', 'independent_guidance_ablation'),
}


def main():
    config = json.loads(Path('configs/arraydps_guidance_ablation.json').read_text())
    assert digest('baselines/arraydps/guidance_ablation.py') == config['source_sha256']
    assert digest('configs/arraydps_overlap_candidates.json') == config['cohort_sha256']
    cases = json.loads(Path('configs/arraydps_overlap_candidates.json').read_text())
    conditions = {r['utterance_id']: r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl')
                  if r['dataset'] == 'libricss'}
    metrics, records, provenance = [], [], []
    signature = None
    for i, case in enumerate(cases):
        control_run = control_raw = None
        for name, (folder, expected_recipe) in PROFILES.items():
            root = Path('results/metrics') / folder / f'case_{i:02d}'
            run = json.loads((root / 'run.json').read_text())
            asr = json.loads((root / 'asr.json').read_text())
            assert json.loads((root / 'input_case.json').read_text()) == case
            assert run['recipe'] == expected_recipe and run['steps'] == 400 and run['trials'] == 1
            assert run['measurements'][0]['seed'] == 2026
            assert run['sigma_min'] == 1e-6 and run['Schurn'] == 30 and run['hop_length'] == 64
            current = tuple(asr[k] for k in ('checkpoint_sha256', 'local_revision', 'device', 'compute_type', 'beam_size', 'normalization'))
            if signature is None:
                signature = current
            assert signature == current
            raw = asr['outputs']['raw_channel_0']
            if name == 'control':
                control_run, control_raw = run, raw
            else:
                assert run['checkpoint_sha256'] == control_run['checkpoint_sha256']
                assert run['upstream_commit'] == control_run['upstream_commit']
                assert raw['hypotheses'] == control_raw['hypotheses']
                assert json.loads((root / 'ablation.json').read_text())['source_sha256'] == config['source_sha256']
            output = asr['outputs']['arraydps_3ch']
            seconds = run['preprocessing_seconds'] + run['measurements'][0]['sampling_and_postfilter_seconds'] + output['asr_seconds']
            gain = damage = correct = 0
            for u in case['utterances']:
                raw_ok = phrase_matches(raw, u['text'], u['start']-case['start'], u['end']-case['start'], .5)['timed_phrase_correct']
                match = phrase_matches(output, u['text'], u['start']-case['start'], u['end']-case['start'], .5)
                ok = match['timed_phrase_correct']
                gain += int(ok and not raw_ok); damage += int(raw_ok and not ok); correct += int(ok)
                records.append(dict(conditions[u['utterance_id']], case=i, action=name,
                    baseline_prediction=output['hypotheses'], channel_subset=[0,1,2],
                    raw_timed_phrase_correct=raw_ok, recovery_success=bool(ok and not raw_ok),
                    damaged_previously_correct=bool(raw_ok and not ok), **match,
                    runtime_seconds=seconds, runtime_unit='Whole two-utterance segment; not additive across its utterances',
                    compute_cost_FLOPs=None, speaker_level_miss=None, speaker_confusion=None,
                    utterance_level_miss=None, false_acoustic_recovery=None, asr_error=None,
                    oracle_boundaries=True, oracle_source_count=True, oracle_activity=False,
                    prediction_status='completed_segment_ASR_only',
                    experiment_profile='Post-result controlled normalization ablation; development only'))
            refs = [asr['references'][u['speaker']] for u in sorted(case['utterances'], key=lambda x: x['start'])]
            cp = output['cpwer']; orc = dataclasses.asdict(orc_word_error_rate(refs, output['hypotheses']))
            metrics.append(dict(case=i, profile=name, reference_words=cp['length'], cp_errors=cp['errors'],
                orc_errors=orc['errors'], cpWER=cp['error_rate'], orcWER=orc['error_rate'],
                seconds=seconds, duration=case['duration'], new_correct=gain, lost_correct=damage,
                timed_phrase_correct=correct, peak_gpu_GiB=run['measurements'][0]['peak_gpu_memory_bytes']/2**30))
            provenance.append(dict(case=i, profile=name, run_sha256=digest(root/'run.json'), asr_sha256=digest(root/'asr.json')))
    df = pd.DataFrame(metrics)
    aggregate = []
    for name, g in df.groupby('profile', sort=False):
        aggregate.append(dict(profile=name, cases=len(g), reference_words=int(g.reference_words.sum()),
            cpWER=float(g.cp_errors.sum()/g.reference_words.sum()), orcWER=float(g.orc_errors.sum()/g.reference_words.sum()),
            warm_processing_RTF=float(g.seconds.sum()/g.duration.sum()), peak_gpu_GiB=float(g.peak_gpu_GiB.max()),
            new_correct=int(g.new_correct.sum()), lost_correct=int(g.lost_correct.sum()),
            timed_phrase_correct=int(g.timed_phrase_correct.sum()), independent_clusters=1, CI=None))
    paired = {}
    for metric in ('cpWER', 'orcWER'):
        p = df.pivot(index='case', columns='profile', values=metric)
        delta = p.independent-p.control
        paired[metric] = dict(improved=int((delta<0).sum()), worsened=int((delta>0).sum()), tied=int((delta==0).sum()),
                             per_case_delta=delta.to_dict())
    summary = dict(status='completed_controlled_software_ablation_development_only', aggregate=aggregate,
        paired=paired, per_utterance_records=len(records), conditions=config, ASR_signature=signature,
        configuration_sha256=digest('configs/arraydps_guidance_ablation.json'), provenance=provenance,
        limitations=['One independent parent; no population CI', 'Hypothesis chosen after original three-recipe outcomes',
            'Same fixed seed, one trial; effects are conditional on other sampler choices',
            'Shared clipping attenuation and numerical epsilon retained; not full paper C.2',
            'Oracle segment boundaries and source count; not blind missed-speaker recovery',
            'Timed-phrase damage does not establish acoustic hallucination', 'Warm measured processing, no FLOPs or candidate detection'])
    out = Path('results/metrics/arraydps_guidance_comparison'); out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    write_jsonl('results/failure_analysis/guidance_timed_phrase_records.jsonl', records)
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.3), gridspec_kw={'height_ratios':[1, 1.1]})
    for col, metric in enumerate(('cpWER', 'orcWER')):
        ax = axes[0,col]
        vals = [100*r[metric] for r in aggregate]
        ax.bar([0,1], vals, width=.55, color=['#E69F00','#0072B2'], edgecolor='white')
        for j,v in enumerate(vals): ax.text(j,v+3,f'{v:.1f}',ha='center',fontsize=8)
        ax.set(xticks=[0,1],xticklabels=['Shared norm','Independent norms'],ylabel=f'Pooled {metric} (%)',ylim=(0,max(vals)*1.23))
        ax.grid(axis='y',alpha=.17)
        delta = np.array(list(paired[metric]['per_case_delta'].values()))*100
        ax = axes[1,col]
        ax.bar(range(len(delta)),delta,color=['#009E73' if v<0 else '#D55E00' for v in delta],width=.65)
        ax.axhline(0,color='#263238',lw=.7)
        extreme = int(np.argmax(abs(delta)))
        ax.annotate(f'{delta[extreme]:+.1f} pp',(extreme,delta[extreme]),xytext=(10,8 if delta[extreme]<0 else -12),textcoords='offset points',fontsize=7)
        ax.set(xticks=range(10),xlabel='Frozen development segment',ylabel=f'Change in {metric}\n(percentage points)')
        ax.margins(y=.15); ax.grid(axis='y',alpha=.17)
    fig.tight_layout()
    save(fig,'arraydps_guidance_ablation',
        'Controlled normalization ablation on the same ten development segments (20 utterances; 228 words; one parent session). '
        'Top: pooled errors. Bottom: paired independent-minus-shared differences; negative values favor independent normalization. '
        'Both conditions use the four paper hyperparameters with the released sampler, original prior, 400 steps and one seed/trial. '
        'The intervention independently normalizes the array/reference gradients and applies the reference weight outside normalization. '
        'The original shared coordinatewise clipping attenuation, epsilon, SNR gate, IVA scaling, filter branch and Heun indices remain. '
        'This post-result development hypothesis is neither a held-out confirmation nor the full C.2 profile. All cases, including outliers, are retained; no one-session population interval is invented.',df)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('provenance','conditions')},indent=2))


if __name__ == '__main__':
    main()
