"""Update descriptive status only after completed, independently validated runs."""
from pathlib import Path
import json
import re


def main():
    s=json.loads(Path('results/metrics/nsd_full_cohort/summary.json').read_text())
    q=json.loads(Path('results/metrics/adaptation_full_cohort/summary.json').read_text())
    v=json.loads(Path('results/logs/nsd_full_validation.json').read_text())
    assert s['recordings']==q['recordings']==v['recordings']==60
    assert v['independently_NIST_scored_recordings']==60
    t=next(a for a in s['aggregate'] if a['split']=='test');c=s['complementarity']
    p=Path('baselines/mca_dcf_ds/status.json');status=json.loads(p.read_text())
    status['state']=f"Original SC and statistical spatial precursor on all 60 LibriCSS recordings; qualified SC-checkpoint NSD branch on all 60 ({s['total_windows']} windows); actual Eq.10-13 candidate-prior quality on all 60; independent RTM/MC and full training remain unverified"
    for evidence in ['results/metrics/nsd_full_cohort/summary.json','results/metrics/adaptation_full_cohort/summary.json','results/logs/nsd_full_validation.json']:
        if evidence not in status['evidence']:status['evidence'].append(evidence)
    status['full_paper_reproduction']=False;p.write_text(json.dumps(status,indent=2)+'\n')
    p=Path('README.md');text=p.read_text();marker='<!-- completed_transfer_nsd_extension -->'
    if marker not in text:
        insertion=f"\n{marker}\n- **NSD·수식10–13 전수 구성요소 평가 추가 완료:** LibriCSS60녹음·{s['total_windows']:,}신경망 윈도와 독립 NIST60채점을 완료했습니다. 테스트 DER는{100*t['DER_before_after']['value'][0]:.2f}%→{100*t['DER_before_after']['value'][1]:.2f}%, 초기 누락301발화 중{t['recovered']}개 활동 복구·기존{t['damaged']}개 훼손입니다.3채널 설정+NSD의301×4행렬 union은{c['union_recovered']}, 최상 고정{c['best_fixed_recovered']}입니다. **검증되지 않은 독립 RTM/MCA 가중치의 대체 재현으로 주장하지 않습니다.** [실험·실패 조건·제약](docs/nsd_full_cohort.md).\n"
        text=text.replace('현재 데이터·실험 결과는 다음과 같습니다.\n','현재 데이터·실험 결과는 다음과 같습니다.\n'+insertion)
    p.write_text(text)
    text=p.read_text();count=len(list(Path('results/figures').glob('*.png')))
    text=re.sub(r'실제 측정만 사용한\d+개 Figure',f'실제 측정만 사용한{count}개 Figure',text)
    text=text.replace('실제 Kaldi/i-vector 및 377.6초 세션 검증,','실제 Kaldi/i-vector 및 전체 LibriCSS 60녹음 NSD·후보 prior 평가,')
    p.write_text(text)
    doc=f'''# Full LibriCSS NSD component and adaptation-prior audit

All 6 development and 54 test recordings ran through the unchanged qualified NSD session adapter. There are **{s['total_windows']:,} actual neural windows**, 5,023 fixed-ID utterance records, {s['failure_condition_rows']} descriptive failure-stratum rows, 120 candidate-prior quality rows and 60 additional independent NIST comparisons. Original prior two-development-recording frontend, probabilities, stitched outputs and Eq10–13 priors reproduce bit-for-bit.

This is the **NSD branch in the released SC DCF-DS checkpoint**, not verified independently trained RTM or MC/MCA weights. The four-slot session adapter combines documented author components and retains its already declared differences. No GT count, activity or identity is passed to inference. Correct words, acoustic artifacts, full SI-SSD, adaptation training and KD are not claimed.

## Measured outcomes

On test, DER changes {100*t['DER_before_after']['value'][0]:.3f}% → {100*t['DER_before_after']['value'][1]:.3f}%. The paired change is {100*t['DER_difference']['value'][0]:+.3f} percentage points, with a 95% nine-parent interval [{100*t['DER_difference']['ci_low'][0]:+.3f}, {100*t['DER_difference']['ci_high'][0]:+.3f}]. Initial <5% activity coverage reaches ≥50% for {t['recovered']}/301 missed utterances; {t['damaged']} previously ≥50%-covered utterances fall below 50%. Fixed-ID exact speaker misses change {t['exact_speaker_misses_before']} → {t['exact_speaker_misses_after_fixed_ID']}. False-alarm speaker-time changes {t['before_false_alarm_seconds']:.3f} → {t['false_alarm_seconds']:.3f} s. Aggregate DER rematches identities; recovery/damage uses the original session mapping unchanged.

The 301×4 success matrix combines three subsets of one statistical spatial predecessor and the qualified neural component. Its GT-aware per-utterance union recovers {c['union_recovered']}; the observed best fixed action ({c['best_fixed']}) recovers {c['best_fixed_recovered']}, gap {c['oracle_gap']}. This ignores cost and harm elsewhere. It is neither a deployable selector nor evidence about four complete models.

## Mechanism and data-quality audits

Of 299 remaining test utterance misses, 95 have no initial mapped identity, 160 have zero selected-window support, and 44 remain missed despite selected support. The 255/299 structural cases distinguish absent decisions from rejected neural posteriors. They do not establish the acoustic cause of the remaining errors.

Every utterance records whether the initial mapped identity exists, the fraction covered by selected NSD windows, and whether a remaining miss occurs without selected support or despite that support. Structurally gated zeros are not mislabeled as neural acoustic decisions. Descriptive strata cover utterance duration, speaker total speaking time, overlap, concurrency, insertion and reappearance; all parent groups enter the bootstrap pool, including zero-denominator groups, and undefined draws are disclosed. These are descriptive component attributions, not unique causal acoustic explanations.

`experiments/adaptation_full_cohort.py` consumes the **actual frequency means saved during original float64 cACGMM inference**. It excludes the noise class and uses the existing exact-sample decision partition, 0.2 spatial threshold and 0.5 NSD threshold. No TF posterior is reconstructed. `experiments/adaptation_full_analysis.py` audits correct solo / target-present overlap / wrong identity / silence with fixed initial IDs. These candidates are not clean audio; full synthesis, adaptation and KD remain unexecuted. Detailed metrics and bootstrap intervals are in `results/metrics/adaptation_full_cohort/summary.json`.

## Execution, verification and cost limits

Exact per-recording commands, source hashes, frozen cohort/threshold locks, real training-bank padding IDs, checkpoint hash, raw probabilities, selected-slot coverage, stitched outputs and timings are retained under `results/metrics/nsd_full_cohort`. The checkpoint SHA256 is `1036bca55b9737f41eed52fc7e4292a805798027e13af45119f920e249ea4091`.

The original test batches 18:27 and 35:40 received SIGTERM (exit 143) after completing indices 18–24 and 35–38. Incomplete outputs 25 and 39 were preserved under `interrupted/`, then reexecuted unchanged; the final batches use at most three recordings. The sender/cause is not established. Successful timings exclude the unmeasured interrupted attempts, previous SC, ASR and scoring; they are not failure-inclusive end-to-end latency. Test successful additional wall time is {t['additional_seconds']:.3f} s; maximum PyTorch allocation is {t['peak_GPU_allocated_bytes']/2**30:.3f} GiB, not device-wide peak memory. The inspection/analysis ran interactively on the same host, so these are execution costs, not a dedicated comparative microbenchmark.

`scripts.validate_nsd_full_cohort` independently replays every original neural overlap aggregation and every candidate-prior overlap gate, verifies hashes and frozen sources, and checks NIST parity. It also checks the selected actions, costs, gains and damage of 132 non-random and 550 random measured-budget outcomes. Figures are `nsd_full_failure_and_damage`, `nsd_spatial_recovery_complementarity`, `adaptation_full_prior_quality`, `nsd_spatial_compute_recovery` and `nsd_spatial_pareto_damage`, each with vector PDF/SVG, 600 DPI PNG, source CSV and English caption. Run commands are in `docs/commands.md` and per-recording logs. Original failed/interrupted logs remain preserved.
'''
    Path('docs/nsd_full_cohort.md').write_text(doc)
    p=Path('baselines/mca_dcf_ds/README.md');text=p.read_text()
    if 'docs/nsd_full_cohort.md' not in text:text+='\n\nFull LibriCSS qualified NSD and Eq10–13 candidate-prior follow-up: [execution, equation-to-code scope and limits](../../docs/nsd_full_cohort.md). This does not supply independently trained RTM/MC weights or complete MCA training.\n'
    p.write_text(text)
    p=Path('baselines/phasecoder/README.md');text=p.read_text()
    if 'docs/phasecoder_transfer.md' not in text:text+='\n\nExecuted exploratory common-gain/signed-decoder transfer and channel/MPE ablation: [results and protocol limits](../../docs/phasecoder_transfer.md). Original failed baseline outputs remain unchanged.\n'
    p.write_text(text)
    print('Updated descriptive status from completed verified component experiments; full seven-paper completion remains false.')


if __name__=='__main__':main()
