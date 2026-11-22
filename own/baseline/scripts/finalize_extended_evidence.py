"""Refresh status/docs only after all three extended evaluations are complete."""
from pathlib import Path
import json


def main():
    five=json.loads(Path('results/metrics/arraydps_five_trials/summary.json').read_text())
    mmar=json.loads(Path('results/metrics/mmar_direct_full/summary.json').read_text())
    mmau=json.loads(Path('results/metrics/mmau_direct_full/summary.json').read_text())
    assert five['total_sampling_trials']==50 and mmar['items']==mmau['items']==1000
    for model in ['arraydps','raise']:
        p=Path('baselines')/model/'status.json';data=json.loads(p.read_text());old=data['state'];remaining=data['remaining']
        if model=='arraydps':
            new='Official prior; four 400-step conditions on ten segments, plus five fixed samples and mixture-only ML selection with matched ASR; original benchmark incomplete'
            evidence='results/metrics/arraydps_five_trials/summary.json'
        else:
            new='Original Qwen2-Audio DIRECT evaluated on all 1000 MMAR and 1000 public MMAU test-mini questions; full RAISE routes remain unexecuted'
            evidence='results/metrics/mmar_direct_full/summary.json'
            data['remaining']='Original prompts/energy convention; authorized Stable Audio/SAM weights and router API access; full-agent MMAR/MMAU and model variants'
            data['original_benchmark_DIRECT_component_evaluated']=True
            data['original_paper_reproduction_complete']=False
            if 'results/metrics/mmau_direct_full/summary.json' not in data['evidence']:data['evidence'].append('results/metrics/mmau_direct_full/summary.json')
        data['state']=new
        if evidence not in data['evidence']:data['evidence'].append(evidence)
        if model=='raise' and 'results/logs/raise_backend_access_20261121.json' not in data['evidence']:
            data['evidence'].append('results/logs/raise_backend_access_20261121.json')
        p.write_text(json.dumps(data,indent=2))
        readme=p.with_name('README.md');s=readme.read_text().replace(old,new).replace(remaining,data['remaining'])
        if evidence not in s:s+='\nLatest complete component evidence: `'+evidence+'`. See [commands](../../docs/commands.md).\n'
        readme.write_text(s)
    p=Path('docs/specs/arraydps.md');s=p.read_text().replace('Seed2026, one trial, RTX5080.', 'Initial pilot: seed 2026, one trial, RTX5080. The fixed-five-sample extension below adds seeds 2027–2030.').replace(
        '| Five-sample max/ML variants | not run | One prespecified trial per pilot case, no GT sample selection |',
        '| Sec.4.2 five-sample mean/SD and mixture-ML | `selection.mixture_snr`, `select_maximum_likelihood`, `experiments.arraydps_five_trial_*` | Five fixed samples per case, original reference-channel FCP SNR, GT-free selection before ASR; SDR A-Max remains unavailable |')
    if '## Fixed five-sample extension' not in s:
        s+='''\n## Fixed five-sample extension\n\nAll ten existing development cases now have five fixed seeds 2026–2030, with the preserved seed2026 outputs reused and 40 new 400-step runs. `tests/test_arraydps_selection.py` independently executes the upstream `FCP.calc_snr` body and checks literal numerical parity. Reference-channel score is 10 [log10(sum(x²)+1e-12)−log10(sum((x−sum(s))²)+1e-12)], matching the driver\'s reported mixture score. First argmax breaks ties. The selector accepts only these scores; it is committed before new ASR evaluation.\n\nWithin-mixture five-sample means/SDs averaged across mixtures (Sec.4.2 aggregation; both ddof=0 and ddof=1 retained), separate corpus-pooled seed statistics, and mixture-ML downstream cpWER/ORC-WER are reported in `results/metrics/arraydps_five_trials/summary.json`. This follows the paper\'s fixed-five-sample procedure while retaining effective released-code parameters. No GT-dependent stop/retry is used. A separate cpWER oracle uses evaluation labels and is explicitly not SDR-based A-Max. Both selectors require all five generations; measured sampling plus selected ASR excludes selector I/O, candidate detection, cold loads and evaluation of unselected outputs. Concurrent CPU/GPU work prevents an isolated timing claim. One parent session prevents population confidence intervals.\n'''
    p.write_text(s)
    p=Path('docs/specs/raise.md');s=p.read_text().replace('Clips longer than30s are rejected, not silently truncated.', 'The reusable backend rejects unannounced inputs longer than 30 s. The full benchmark driver described below explicitly applies a logged 30 s prefix before that backend call.').replace('real MMAR fixture executed','all 1,000 original MMAR and 1,000 public MMAU test-mini questions executed; fixed reconstructed prompt')
    s=s.replace('Only one MMAR fixture is present, not both complete benchmarks. Full routing/extraction/imagination runs, original prompt recovery, model variants, benchmark accuracy and stage-cost comparisons are still unexecuted.',
        'All 1,000 original MMAR waveforms and 1,000 public MMAU test-mini waveforms are now verified and the DIRECT component is scored on every question. Full routing/extraction/imagination, original prompt recovery, model variants, hidden-answer MMAU test and full-agent stage-cost comparisons remain unexecuted.')
    if '## Full MMAR DIRECT component' not in s:
        s+='''\n## Full MMAR DIRECT component\n\nThe same frozen original Qwen checkpoint now processes all 1,000 questions, without answer keys, cues, rubrics or reasoning in the inference plan. The model/prompt/plan/source hashes are locked before inference. One previously exposed debug question is disclosed; the other 999-item score is also reported. No prompt or threshold tuning used these outputs. Foundation-model pretraining overlap with public clips was not audited; local answer-key isolation does not guarantee absence of pretraining contamination.\n\nThe archive SHA256 is `a84cea951de2e4ef9fbf23a003a7f6a4e319df7d62bf3a36c4f09efc56612c12`. Official `audio_path` rather than `id + .wav` resolves 46 edited/renamed clips. Seventeen clips exceed 30 s. The benchmark driver explicitly retains the first 480,000 mono 16 kHz samples, matching the released feature extractor\'s default crop exactly (saved parity test), and records every discarded sample. The reusable backend still rejects unannounced long input. Arithmetic mono mixing and polyphase resampling are disclosed local frontend choices. Full duration is not claimed for those 17 items.\n\nThe original author answer scorer is downloaded at commit `3bce090a967db576c8ad433b290a8da582d6d2a0` and executed unchanged after letter-to-choice mapping. Invalid answers count as incorrect under the frozen primary option policy. Their unmodified raw text is also passed to the author scorer, which may credit a semantically matching but format-invalid answer; both scores and their separate confidence intervals are retained. No output is repaired. The unmodified token-set scorer also accepts some incorrect valid options; all observed disagreements and a complete choice-collision audit are retained. Results, 913 source-video clusters, 2,000-replicate CIs, subgroup counts, GPU memory and every actual question runtime are in `results/metrics/mmar_direct_full/`. These QA annotations do not provide multi-speaker activity or DOA. This completed backbone evaluation is not full RAISE. A renewed actual access check still returns 403 for the two gated models and finds no router API key (`raise_backend_access_20261121.json`).\n'''
    p.write_text(s)
    p=Path('README.md');s=p.read_text()
    s=s.replace('실제 측정만 사용한33개 Figure','실제 측정만 사용한34개 Figure')
    s=s.replace('실제 Qwen2-Audio DIRECT 경로의 원본 MMAR1샘플 추론, 세 경로의 실제 backend adapter','원본 Qwen2-Audio DIRECT의 MMAR 전체1,000문항 평가, 세 경로의 실제 backend adapter')
    s=s.replace('router API, 전체 benchmark','router API, 전체 RAISE benchmark')
    s=s.replace('실제 측정만 사용한29개 Figure','실제 측정만 사용한34개 Figure')
    if '추가 5회 샘플링' not in s:
        a={x['action']:x for x in five['aggregate']};ml=a['mixture_ML'];ci=mmar['strict_ci95_source_bootstrap']
        block=(f"- **추가 5회 샘플링 완료:** ArrayDPS 10구간에서 총 50회 400-step 추론(40회 추가)을 평가했습니다. 혼합음만으로 선택한 결과의 cpWER는 {100*ml['cpWER']:.2f}%, 새로 맞힌/훼손한 timed phrase는 {ml['new_correct']}/{ml['lost_correct']}개입니다. 기존 1회·5회 평균·혼합음 선택·분석용 lexical oracle을 구분했습니다. [실행·분석 근거](results/metrics/arraydps_five_trials/summary.json).\n"
               f"- **MMAR DIRECT 전체 평가 완료:** 공식 1,000문항 모두 실제 추론하고 원저자 scorer로 채점했습니다. 사전 고정한 형식 규칙의 정확도 {mmar['strict_correct']}/1,000={100*mmar['strict_accuracy']:.2f}%이며, 원저자 채점기 점수는 {100*mmar['accuracy']:.2f}%입니다. 엄격한 점수의 95% 원본 영상 단위 CI [{100*ci[0]:.2f},{100*ci[1]:.2f}]입니다. 17개 긴 입력의 명시적 30초 제한, 재구성 프롬프트, 잘못된 답변을 모두 기록했습니다. 전체 RAISE가 아닌 DIRECT 구성요소 평가입니다. [질문별 기록·요약](results/metrics/mmar_direct_full/summary.json).\n\n")
        s=s.replace('현재 데이터·실험 결과는 다음과 같습니다.\n\n','현재 데이터·실험 결과는 다음과 같습니다.\n\n'+block)
    p.write_text(s)
    p=Path('README.md');text=p.read_text()
    if 'MMAU 공개 test-mini 전체 평가 완료' not in text:
        note=f"- **MMAU 공개 test-mini 전체 평가 완료:** 같은 원본 Qwen DIRECT 설정으로 1,000문항 모두 평가했습니다. 사전 고정한 형식 규칙의 정확도 {mmau['strict_correct']}/1,000={100*mmau['strict_accuracy']:.2f}%, 원저자 채점기 점수는 {100*mmau['accuracy']:.2f}%입니다. 별도 정답 비공개 9,000문항 및 전체 RAISE 결과와 구분합니다. [실행·채점 근거](results/metrics/mmau_direct_full/summary.json).\n\n"
        text=text.replace('현재 데이터·실험 결과는 다음과 같습니다.\n\n','현재 데이터·실험 결과는 다음과 같습니다.\n\n'+note)
    text=text.replace('MMAR 전체1,000문항 평가','MMAR1,000문항·MMAU 공개1,000문항 평가')
    p.write_text(text)
    p=Path('docs/specs/raise.md');text=p.read_text()
    if '## Public MMAU test-mini completion' not in text:
        text+='\n## Public MMAU test-mini completion\n\nAll 1,000 public test-mini questions have also run with the identical frozen DIRECT configuration. This is not the 9,000hidden-answer test partition, and the RAISE paper does not identify the partition/version it used. Git commit 110127f54c0dfba3faa5ec9feee4a7e4148679c5 and HF revision ccd9696c0111ea7060827598f310558df0b71b0a are pinned; all question/choice/answer fields match after stripping HF option-letter prefixes. Exact encoded audio bytes are preserved. The unchanged author scorer uses `model_output` (not the README field name); all 1,000 items are scored. The frozen strict option policy is the primary metric; the unchanged author score is reported separately, since it can credit format-invalid raw responses. Duplicate waveforms are clustered by SHA256 for descriptive uncertainty; original recording lineage is unavailable. Results and limitations are in `results/metrics/mmau_direct_full/summary.json`. The original backend routes and model-variant comparisons remain unexecuted.\n'
    p.write_text(text)
    p=Path('README.md');text=p.read_text()
    if '누락 원인 추적' not in text:
        s=json.loads(Path('results/metrics/sc_miss_mechanisms/summary.json').read_text())
        note=(f"- **누락 원인 추적:** 초기 군집화가 완전히 놓친 테스트 화자–녹음 9사례 모두 일부 단독 발화가 VAD와 최종 활동 출력에 남았습니다. 단독 발화 {s['missed_speaker_solo_seconds']:.2f}초 중 {s['missed_speaker_solo_vad_seconds']:.2f}초({100*s['missed_speaker_solo_vad_recall']:.2f}%)입니다. 단순한 VAD 미검출만으로 이 화자 누락을 설명할 수 없으며, 임베딩·군집화·ID 매칭 중 원인 식별은 추가 통제 실험이 필요합니다. [480개 화자 사례 감사](results/metrics/sc_miss_mechanisms/summary.json).\n\n")
        text=text.replace('현재 데이터·실험 결과는 다음과 같습니다.\n\n','현재 데이터·실험 결과는 다음과 같습니다.\n\n'+note)
        p.write_text(text)
    p=Path('docs/asset_search.md');text=p.read_text()
    text=text.replace('Real DIRECT path executed on one original MMAR fixture.', 'Real DIRECT path now evaluated on all 1,000 MMAR and 1,000 public MMAU test-mini questions; original scorer and frozen strict option policy are reported separately.')
    if '## Complete public QA assets and scoring audit' not in text:
        text+='\n## Complete public QA assets and scoring audit\n\nThe full [MMAR archive](https://huggingface.co/datasets/BoJack/MMAR) and [MMAU public test-mini](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini) are pinned, downloaded, and checksum verified. All 2,000 audio-question pairs were actually processed by the original Qwen2-Audio DIRECT backbone. The public MMAU partition is not the 9,000 hidden-answer test set; the RAISE paper does not pin its partition. Exact revision, byte-preserving extraction, metadata agreement and audio hashes are under `data_external/mmar`, `data_external/mmau` and `docs/sources/mmar`, `docs/sources/mmau`. Original author scorers are preserved and executed unchanged. Their unordered token-set rule can credit incorrect order-sensitive choices; complete audits and the separate frozen strict score are retained. Original full RAISE routes remain blocked by the recorded generator/extractor access rejection and missing router credential.\n'
    p.write_text(text)
    print('Updated measured-only documentation and baseline states')


if __name__=='__main__':main()
