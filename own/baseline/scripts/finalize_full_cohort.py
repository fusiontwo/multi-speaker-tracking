"""Publish status only after actual full-cohort inference/scoring/audits exist."""
from pathlib import Path
import json


def append_once(path,heading,body):
    p=Path(path);s=p.read_text()
    if heading in s:s=s.split(heading)[0].rstrip()+'\n'
    p.write_text(s+'\n'+heading+'\n\n'+body.strip()+'\n')


def main():
    from evaluation.io import digest
    checks=json.loads(Path('results/logs/full_cohort_validation.json').read_text())
    cc=json.loads(Path('results/logs/spatial_channel_validation.json').read_text())
    assert checks['spatial_summary_sha256']==digest('results/metrics/estimated_spatial_full/summary.json')
    assert checks['count_summary_sha256']==digest('results/metrics/sc_count_oracle/summary.json')
    assert cc['summary_sha256']==digest('results/metrics/estimated_spatial_channels/summary.json')
    assert cc['budget_summary_sha256']==digest('results/metrics/estimated_spatial_channels/budget_summary.json')
    root=Path('results/metrics')
    full=json.loads((root/'estimated_spatial_full/summary.json').read_text())
    count=json.loads((root/'sc_count_oracle/summary.json').read_text())
    budget=json.loads((root/'estimated_spatial_budget/summary.json').read_text())
    channels=json.loads((root/'estimated_spatial_channels/summary.json').read_text())
    channel_budget=json.loads((root/'estimated_spatial_channels/budget_summary.json').read_text())
    s=next(x for x in full['aggregate'] if x['split']=='test' and x['scope']=='all')
    c=next(x for x in count['aggregate'] if x['split']=='test')
    state_path=Path('baselines/mca_dcf_ds/status.json');state=json.loads(state_path.read_text())
    state['state']='Original SC and statistical spatial predecessor on all60LibriCSS recordings; count-only oracle, fixed-ID damage and measured-cost session allocation complete; full trained MCA incomplete'
    for name in ['estimated_spatial_full','sc_count_oracle','estimated_spatial_budget','estimated_spatial_channels']:
        evidence=f'results/metrics/{name}/summary.json'
        if evidence not in state['evidence']:state['evidence'].append(evidence)
    state['full_paper_reproduction']=False;state['trained_local_full_dataset_evaluation']=False
    state_path.write_text(json.dumps(state,indent=2))
    text=f'''The original estimated-prior spatial predecessor now runs on all60 LibriCSS recordings (6dev,54test),780 complete90s/45s-hop windows, without GT activity, count or identity. The unchanged original-capacity subset and explicit nine-state allocation extension (1dev+10test) are reported separately. The original MATLAB VAD operations remain unchanged; Octave independently checks the capacity adaptation. Every final activity array replays bitwise from saved exact Boolean VAD decisions. Raw float64 TF posteriors are fully computed then hashed; frequency means and decisions are retained, not quantized acoustic substitutes.

Test pooled DER: {100*s['before_DER'][0]:.4f}%→{100*s['after_DER'][0]:.4f}%. Paired change {100*s['paired_DER_delta'][0]:.4f} percentage points,95% parent-bootstrap interval [{100*s['paired_DER_delta'][1]:.4f},{100*s['paired_DER_delta'][2]:.4f}],9parent sessions. Fixed initial IDs yield {s['recovered_activity']}/{s['initial_misses']} recovered utterance misses and {s['damaged_previous_activity']} previously covered utterances falling below50%. Exact-zero fixed-mapping speaker misses: {s['fixed_mapping_exact_speaker_misses_before']}→{s['fixed_mapping_exact_speaker_misses_after']}. False-alarm speaker-time: {s['before_false_alarm_seconds']:.3f}→{s['after_false_alarm_seconds']:.3f}s. All5,023utterances and480speaker-time ledgers are retained. Independent NIST checks agree on all60new outputs. Ordinary DER/JER may rematch IDs; recovery/damage never rematch.

The count-only intervention supplies the correct count8 to the unchanged original NME CLI on all60recordings. Forty original-eight controls remain byte-identical. Test complete misses9→3, but only3/9initial misses reach50% recall;2new complete misses arise specifically from9→8 count reductions. Test DER18.6280%→18.5179%;paired change−0.1101pp,95%CI[−0.5970,+0.4091]. Reclustering requires independently optimal assignment, so this is coverage intervention, not fixed-ID recovery. Every one of these60outputs also has independent NIST checks. Full cluster-to-reference and solo-speech overlap audits are saved.

The measured-cost extension evaluates54whole-recording actions over11budgets,44nonrandom policy rows and550random rows. It charges the complete audio-only cluster-margin feature pass and heuristic selection time, and solves gain/damage-constrained integer oracles to optimality. This is session allocation using one action, not utterance detection, channel choice, multi-model scheduling or deployed latency. See `results/metrics/estimated_spatial_budget/summary.json`.

The initial long-lived GPU process ran16recordings then exhausted memory. The failed log is preserved; a fresh process completed the same failing recording, and all remaining recordings use the original frozen numerical code in fresh processes. No window/dtype/model change was made. Recorded successful work includes measured fresh-process startup/exit where available; unmeasured initial startup, failed-attempt cost and operator downtime are excluded. Two real90s memory microbenchmarks have three repeats each, exact raw-output equality to original batch hashes and validated CuPy allocation high-water counters. These exclude CUDA/library allocations outside the default pool and are not full-device/full-corpus peaks. FLOPs remain unmeasured.

Equation/code additions: original predecessor VAD→`spatial_streaming.StreamingAuthorVad` (exact decision statistics, no numerical-method substitution); fixed-ID interval partition→`evaluation.activity_change.identity_activity_ledger`; original NME count input→`experiments.sc_count_oracle`; measured cost integer oracle→`experiments.spatial_session_budget`. The latter two are explicitly analytical interventions, not paper methods. NSD/RTM/MC training, SI-SSD, adaptation and KD remain distinct unfinished requirements.
'''
    comp=channels['complementarity']
    text+=f'''\nMatched channel extension: two additional fixed physical subsets [0,1] and [0,2,4,6] run on all60recordings, adding120recordings/1,560windows/120NIST comparisons. Alongside unchanged full7channel results,15,069utterance/action rows and a301-by-3initial-miss matrix are retained. The unrestricted per-utterance oracle recovers{comp['union_recovered']} versus{comp['best_fixed_recovered']} for the best fixed subset (gap{comp['oracle_gap']}). These are3subsets of one statistical method, not3models. The multiple-choice cost oracle allows at most one action per recording and separates GT recording selection from GT channel choice. All99nonrandom and550random budget rows are retained. See `estimated_spatial_channels/summary.json` and `budget_summary.json`.\n'''
    append_once('docs/sc_initializer.md','## Full-cohort spatial refinement and controlled count follow-up',text)
    append_once('docs/sc_initializer.md','## Channel outcome and posterior audit',
        'The tested smaller subsets add no unique recovery beyond the7channel action: the unrestricted activity-recovery union and best fixed action both recover150initial misses. Two channels recover17 but damage2,672previously covered utterances; four channels recover124 and damage50; seven recover150 and damage7. At half measured budget, dynamic and best fixed-subset oracles recover137and129, but the dynamic action also damages8utterances. A zero-coarse-damage constraint reduces dynamic recovery to134. This supports only a conditional cost trade-off, not expanded recoverability. The saved-intermediate audit finds mean noise/garbage posterior92.41%for2channels versus60.32%for7channels; the two-channel zero-frame removal count is0. No threshold was changed. Full180recording/action records and interpretation limits are in `results/metrics/estimated_spatial_channels/posterior_audit.json`.')
    p=Path('docs/sc_initializer.md');p.write_text(p.read_text().replace('Forcing eight clusters has not been tested and is not assumed to restore the correct identities.','The subsequent count-only intervention below explicitly tests forcing eight clusters; its results do not guarantee recovery of the correct identities.').replace('Two predeclared development conditions (0L,OV40; one parent) receive','The initial pilot, retained separately, applied to two predeclared development conditions (0L,OV40; one parent). These conditions receive'))
    append_once('docs/specs/mca_dcf_ds.md','## Verified full-cohort extension',text)
    append_once('baselines/mca_dcf_ds/README.md','## Full-cohort execution',
        'All60 original SC/spatial-predecessor recordings,60count-only oracle outputs and the session-budget study are complete. [Evidence, equation/code mapping, numerical differences and commands](../../docs/sc_initializer.md). These component evaluations do not establish full trained MCA reproduction.')
    p=Path('README.md');readme=p.read_text().replace('및2개 개발 녹음 공간 정제 검증','및 전체60녹음 공간 정제·정답 화자 수 통제·고정 ID 훼손·녹음 단위 비용 분석').replace('실제 측정만 사용한34개 Figure','실제 측정만 사용한44개 Figure')
    note=f'''- **전체 공간 처리 추가 완료:** LibriCSS60녹음·780윈도 실행과 독립 채점을 마쳤습니다. 테스트 DER18.63%→{100*s['after_DER'][0]:.2f}%, 초기 누락 {s['initial_misses']}발화 중 {s['recovered_activity']}개 복구, 이전 발화 {s['damaged_previous_activity']}개 훼손입니다. 정답 입력 없이 실행했고 복구·훼손은 초기 ID를 고정했습니다. 9개 슬롯이 필요한11녹음은 원8슬롯과 분리 보고합니다. [전체 근거](docs/sc_initializer.md#full-cohort-spatial-refinement-and-controlled-count-follow-up).
- **정답 화자 수 통제 완료:** 60녹음의 원 NME에 화자 수8만 제공했습니다. 테스트 완전 누락9→3이지만, 초기9사례 중50%이상 회복은3사례이고 9→8축소에서2사례가 새로 완전 누락됐습니다. DER 차이의95%CI는0을 포함합니다. GT count를 쓰는 분석용 실험입니다.
- **추가 비용·훼손 분석:** 54테스트 녹음에서 실제 처리 비용을 사용한11개 예산,44정책 조건·550random 조건을 평가했습니다. 단일 공간 처리 행동의 녹음 선택 분석이며, 미측정 후보 탐지나 다중 모델 정책을 완료했다고 주장하지 않습니다. [실험 결과](results/metrics/estimated_spatial_budget/summary.json).

'''
    note+=f"- **2·4·7채널 전수 비교:** 추가120녹음·1,560윈도와 채점 검증을 완료했습니다. 초기 누락301발화의3개 채널 설정 성공 행렬에서 union복구{comp['union_recovered']}, 최상 고정 설정{comp['best_fixed_recovered']}, Oracle gap{comp['oracle_gap']}입니다. 같은 방법의 채널 ablation이며7개 모델 비교가 아닙니다. [채널·연산 분석](results/metrics/estimated_spatial_channels/summary.json).\n\n"
    if '**전체 공간 처리 추가 완료:**' not in readme:readme=readme.replace('현재 데이터·실험 결과는 다음과 같습니다.\n\n','현재 데이터·실험 결과는 다음과 같습니다.\n\n'+note)
    p.write_text(readme)
    commands='''```bash
.venv/bin/python -m tests.integration_spatial_streaming
.venv/bin/python -m experiments.sc_count_oracle prepare
.venv/bin/python -m experiments.sc_count_oracle run
.venv/bin/python -m experiments.sc_count_oracle_analysis
.venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/sc_count_oracle
.venv/bin/python -m experiments.spatial_full_cohort prepare
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-gpu/bin/python -m experiments.spatial_full_cohort run
# Original batch OOM is retained. Same frozen numerical code resumed in fresh processes:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-gpu/bin/python -m experiments.spatial_full_resume
.venv/bin/python -m evaluation.run --predictions results/metrics/estimated_spatial_full/dev/predictions.jsonl --output results/metrics/estimated_spatial_full/dev/evaluation
.venv/bin/python -m evaluation.run --predictions results/metrics/estimated_spatial_full/test/predictions.jsonl --output results/metrics/estimated_spatial_full/test/evaluation
.venv/bin/python -m experiments.spatial_full_analysis
.venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/estimated_spatial_full
.venv-gpu/bin/python -m experiments.spatial_memory_profile
.venv/bin/python -m experiments.spatial_budget_features prepare
.venv/bin/python -m experiments.spatial_budget_features run
.venv/bin/python -m experiments.spatial_session_budget
.venv/bin/python -m experiments.spatial_turn_dynamics
.venv/bin/python -m experiments.spatial_channel_ablation prepare
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-gpu/bin/python -m experiments.spatial_channel_ablation run
for profile in channel2 channel4; do
  for split in dev test; do
    .venv/bin/python -m evaluation.run --predictions results/metrics/estimated_spatial_channels/$profile/$split/predictions.jsonl --output results/metrics/estimated_spatial_channels/$profile/$split/evaluation
  done
  .venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/estimated_spatial_channels/$profile
done
.venv/bin/python -m experiments.spatial_channel_analysis
.venv/bin/python -m experiments.spatial_channel_budget
.venv/bin/python -m experiments.spatial_channel_uncertainty
.venv/bin/python -m experiments.spatial_channel_posterior_audit
.venv/bin/python -m scripts.validate_spatial_channels
.venv/bin/python -m scripts.validate_full_cohort
.venv/bin/python -m scripts.finalize_full_cohort
.venv/bin/python -m scripts.availability
.venv/bin/python -m scripts.reports
```

All prepare/new-run directories are exclusive. Do not overwrite immutable runs to rerun; use a separate copy/output root. Actual original commands, count-analysis failed assertion and correction, OOM/recovery, independent NIST, memory counters and tests remain in `results/logs`. Count evaluation used the same `evaluation.run` command with root `sc_count_oracle` for both splits. The initial count-analysis exact floating sum assertion was corrected to a1e−7 roundoff tolerance; scoring data/settings were unchanged. Feature definitions were frozen before full spatial analysis. Runtime includes successful observed work, not an invented failed-attempt total.
'''
    append_once('docs/commands.md','## Full-cohort spatial, count and budget execution',commands)
    append_once('docs/asset_search.md','## Full-cohort follow-up source audit',
        'Raw200 responses, source URLs, timestamps and hashes for ten renewed official GitHub/HF checks are retained under `docs/sources/asset_search/full_cohort_followup/`. NBSS issue43 has no verified author weight link; inspected NBSS/NSD/DCF GitHub release arrays remain empty. PATSE and Beyond DER exact-name searches did not verify a new target checkpoint. This only records checked locations, not global nonexistence. The additional full-cohort studies use already verified original component assets; no unrelated model was substituted.')
    print('Published only completed full-cohort evidence; full-paper flags remain false.')


if __name__=='__main__':main()
