"""Publish a Korean completion register from measured artifacts and explicit outstanding dependencies."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from evaluation.io import digest

ROOT=Path('results/metrics')
OUT=Path('results/observations/paper_reproduction_status_ko.md')


def main():
    presentation=json.loads(Path('results/logs/presentation_validation.json').read_text())
    proof=json.loads(Path('results/logs/measured_recovery_validation.json').read_text())
    for rep in presentation['reports']:
        if digest(OUT.parent/(rep['name']+'.pdf'))!=rep['sha256']:raise ValueError('Stale report validation')
    if len(presentation['figures'])!=proof['figure_formats_validated']:raise ValueError('Stale measurement validation')
    tests=Path('results/logs/original_asset_followup_tests.log').read_text().splitlines()[-1]
    if ' passed' not in tests or 'failed' in tests or 'error' in tests:raise ValueError('No successful test run')
    lines=['# 7종 다중화자 Baseline 재현 현황','',datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')+' 기준. **원 논문의 학습·추론·전체 평가표까지 확인된 모델은 0/7종**이다. 아래 단위별 완료는 원 논문과 동일한 성능을 입증하는 범위와 구분했다.','','| 모델 | 실행·검증을 마친 범위 | 완료에 필요한 사항 |','|---|---|---|']
    vox=(ROOT/'beyond_der_voxconverse/summary.json').is_file()
    ramc=(ROOT/'beyond_der_ramc/summary.json').is_file()
    eda=(ROOT/'beyond_der_local/analysis_eda/summary.json').is_file()
    test_names=['NOTSOFAR·LibriCSS','AMI 16회의 × 두 마이크 × 세 설정']
    if vox:test_names.append('VoxConverse 232녹음 × 세 설정')
    if ramc or (ROOT/'ramc_official_member_identity/complete.json').exists():test_names.append('MagicData-RAMC 원 배포 음성·전사 확인 43대화 × 세 설정')
    elif (ROOT/'beyond_der_ramc_repack/summary.json').exists():test_names.append('MagicData-RAMC 시험 전용 재배포본 43대화 × 세 설정')
    for key,title in [('aishell4','AISHELL-4'),('alimeeting','AliMeeting')]:
        if (ROOT/('beyond_der_'+key)/'summary.json').exists():test_names.append(title+' 시험 회의 20개 × 세 설정')
    if (ROOT/'beyond_der_dihard_sample/summary.json').exists():test_names.append('DIHARD III 배포자 시험 예시 1개 × 네 설정')
    if Path('results/failure_analysis/beyond_der_missed_speakers/summary.json').is_file():
        test_names.append('지정 코퍼스에서 4개 모델의 화자별 5% 미만 누락·완전 누락·단독 발화 오류 대조')
    for profile in ('gated_duration','hybrid_duration'):
        if (ROOT/'beyond_der_local_loss_comparison'/profile/'scores/summary.json').is_file():
            test_names.append(profile+' 추가 학습과 시험 183녹음 NIST 검산')
    if eda:test_names.append('로컬 EDA와 TA 비교')
    if (ROOT/'mcorec_roster/summary.json').is_file():test_names.append('MCoRec 시험 67개 세션의 대상자 명단 크기와 4개 모델 비교')
    if (ROOT/'mcorec_development_diarization/publication.json').is_file():
        test_names.append('MCoRec 개발 25개 세션의 구간 정답을 사용한 4개 모델 NIST 교차 채점')
    replay=(ROOT/'patse_replay_transfer/summary.json').is_file()
    geom=(ROOT/'patse_replay_geometric/first_dialogue/acoustic_summary.json').is_file()
    pairs=[json.loads(p.read_text()) for p in sorted((ROOT/'replay_steering_choice').glob('*/summary.json'))]
    strata=[v for v in pairs if v['condition']!='all']
    physical=sum(v['recordings'] for v in strata)
    rsl_dir=ROOT/'phasecoder_rsl_test'
    rsl_path=next(rsl_dir/name for name in ('whole_test_directory.json','recovered_first60/native_scores.json','gain_pre_reset36/summary.json','gain_first12/summary.json') if (rsl_dir/name).is_file())
    rsl=json.loads(rsl_path.read_text())
    small_updates='8·100회 업데이트' if (ROOT/'spatialnet_first_periodic_libricss/summary.json').is_file() else '8회 업데이트'
    if (ROOT/'spatialnet_thousand_updates_libricss/first/summary.json').exists():small_updates='8·100·1,000회 업데이트'
    live=(ROOT/'spatialnet_selective_asr/summary.json').is_file()
    rows=[
      ('Beyond DER','원 인용 EEND 생성기 8녹음·531개 소스 배치, 사전학습 3회 업데이트, 로컬 TA 세 설정 학습, '+', '.join(test_names),'원 80,000시간 사전학습과 원 전체 평가 코퍼스 및 표'),
      ('MCA-DCF-DS','LibriCSS 60녹음의 초기화·공간 경로, 25,026 합성 혼합, 원 NOTSOFAR 7채널 훈련/검증 crop으로 6회 MC 업데이트 및 독립 6개 crop MVDR·동일 타깃 14개의 채널/마스크 비교'+(' 및 별도 6장면의 3초/12.8초 마스크·공분산 대조' if (ROOT/'mca_long_context/summary.json').exists() else ''),'독립 RTM, 저자 MC 설정·가중치, 저자 simulation teacher를 사용한 원 적응·KD 결과표'),
      ('SpatialNet','공식 Small/Large 구조·감독 학습 경로, 132,553 원 FLAC 해시 및 1·2·3화자 mixer 일치 확인, Small '+small_updates+' 후 LibriCSS 54녹음 각 1발화 원 BLSTM/Kaldi WER, 독립 NOTSOFAR 시뮬레이션 1,027프레임 초기 표현 probe','전체 Small/Large 학습, 원 조건의 held-out 분리·ASR 및 최종 가중치 및 제거 후 재학습 ablation'),
      ('PATSE','TIGER-Large, 물리적 배열 감독 pilot 28회 업데이트, LOCATA 44개 타깃과 깨끗한 LibriReplay 285개 스트림'+(', 실녹음 260개 전체 empirical steering 전사' if replay else '')+(', 수식 7의 한 대화·4개 배치 음향 채점' if geom else '')+(f', 수식 7과 실측 지연의 동일 녹음 {physical}개 전사·연산 예산 대조' if physical else ''),'원 50h/6h 감독 장면과 완성 가중치, 원 LibriReplay/TEIDAN 전체 결과'),
      ('PhaseCoder',f'공식 JAX 체크포인트 95개 텐서, LOCATA 31녹음, 저자 RSL2019 시험 디렉터리 녹음 {rsl["recordings"]}개의 두 gain 조건 채점','원 물리 label/정규화·elevation 범위, '+('발표 수치의 정확한 VAD·클래스 좌표·채점 프로토콜' if rsl.get('source_archive_complete') else '저자 80개 목록과 정확한 평가 프로토콜')),
      ('ArrayDPS','공식 prior와 400단계 분리, LOCATA 15녹음 전체, 저자 SMS-WSJ 예제 5개 재채점','라이선스 WSJ0/1에서 만든 원 시험 혼합 전체와 원 설정별 평가'),
      ('RAISE','MMAR/MMAU DIRECT 총 2,000문항, Stable Audio/Qwen IMAGINE 및 SAM-Audio EXTRACT 실제 사례','보류한 유료 semantic router를 포함한 전체 경로, 원 프롬프트·검증 설정과 2,000문항 full-agent 평가')]
    for idx,(model,checked,needed) in enumerate(rows):
        if model=='MCA-DCF-DS' and (ROOT/'mca_reconstructed_teacher_corpus/completion.json').is_file():
            checked+=', 별도 teacher 감독용 원 train 72·dev 36개 회의의 실제 훈련 혼합 및 native i-vector'
            if (ROOT/'mca_reconstructed_teacher/completion.json').is_file():checked+=', 독립적으로 최적화한 로컬 teacher의 3 epoch 훈련·개발 선택'
            if (ROOT/'mca_five_epoch_local_teacher/dev/first.json').is_file():checked+=', LibriCSS 개발 세션 5 epoch KD와 전후 NIST 채점'
            if (ROOT/'mca_five_epoch_local_teacher/test/first.json').is_file():checked+=', 첫 시험 녹음에서도 독립 5 epoch 적응 및 채점'
            kd=ROOT/'mca_five_epoch_local_teacher'
            if (kd/'dev/first.json').is_file():
                counts=[len(list((kd/part).glob('[0-9][0-9][0-9]/complete.json'))) for part in ('dev','test')]
                checked+=f", 완료 기록 기준 LibriCSS 개발 {counts[0]}/6·시험 {counts[1]}/54개 독립 5 epoch 적응"
            init=Path('results/failure_analysis/notsofar_initializer_full/summary.json')
            if init.is_file():
                study=json.loads(init.read_text())
                checked+=f", 공식 NOTSOFAR {study['meetings']}회의·{study['devices']}장치 전체에서 단일 채널 SC→NSD·발화별 고정 ID·NIST 채점"
            if (ROOT/'notsofar_challenge_nsd_spatial/test/scores_first_pair/summary.json').is_file():checked+=', NOTSOFAR 첫 시험 회의의 두 7채널 장치에서 NSD→WPE/cACGMM 활동·공식 Whisper tcpWER'
            if (ROOT/'mca_joint_original_crops/summary.json').is_file():
                study=json.loads((ROOT/'mca_joint_original_crops/summary.json').read_text())
                checked+=f", 원 시뮬레이션에서 NSD와 MC를 함께 {study['epochs']} epoch·{study['updates']}회 최적화"
            if (ROOT/'notsofar_adapted_separation/test/scores_first_pair/summary.json').is_file():checked+=', 실제 회의의 적응 NSD→MC→MVDR 출력별 Large-v3 재인식'
            if (ROOT/'mca_joint_near_field/source_evaluation.json').is_file():
                checked+=', 12.8초·240회 동일 학습 예산에서 근접 음원 구성 교체 전후 독립 검증 소스 36개 SI-SDR 비교'
        if model=='PATSE' and (ROOT/'patse_full_dialogue_recovery/milestone_71.json').exists():
            checked+=', 재개한 로컬 훈련 71번째 방 optimizer 저장 확인'
        if model=='PATSE' and (ROOT/'patse_author_activity/summary.json').is_file():
            checked+=', TEIDAN 저자 공개 예시의 5가지 방법·15개 출력에서 동일 VAD로 동시 활성 시간 비교'
        if model=='SpatialNet' and (ROOT/'spatialnet_full_source_recovery/milestone_2100.json').exists():
            step=json.loads((ROOT/'spatialnet_full_source_recovery/milestone_2100.json').read_text())
            checked+=f', 중단 전후 두 단계 수치 대조와 {step["updates"]:,}회 optimizer 저장 확인'
        if model=='SpatialNet' and (ROOT/'spatialnet_thousand_updates_libricss/all/summary.json').is_file():
            checked+=', Small 1,000회 모델로 시험 4,479발화 전체 채점'
        if model=='SpatialNet' and (ROOT/'spatialnet_large_eight_updates/summary.json').is_file():
            checked+=', 같은 8회 업데이트 Small/Large의 시험 54발화 원 Kaldi 대조'
        if model=='ArrayDPS' and (ROOT/'notsofar_matched_acoustics/summary.json').is_file():
            checked+=', 동일 NOTSOFAR 시뮬레이션 검증 구간의 4·7채널 비교'
        if model=='RAISE' and (ROOT/'mmau_speaker_count/summary.json').is_file():
            checked+=', MMAU 다중화자 수 질문 29개의 원 음성·입력 절단별 계수 오차'
        if model=='SpatialNet' and (ROOT/'spatialnet_author_demos/summary.json').exists():
            checked+=', 저자 학습 Small/Large의 공개 LibriCSS 원 출력 전사 재채점'
            if (ROOT/'spatialnet_author_reverb/summary.json').exists():checked+=' 및 REVERB 10예제·60개 출력 SRMR'
        rows[idx]=(model,checked,needed)
    lines+=['| '+' | '.join(r)+' |' for r in rows]
    lines+=['','## 실험 A–E','','| 실험 | 실측 완료 사례 | 남은 범위 |','|---|---|---|',
        '| A 실패 | LibriCSS 4,479발화에 동일한 초기 누락 기준을 적용. 로컬 TA/EDA 732개 조건과 AMI·VoxConverse·AISHELL-4·AliMeeting을 NIST로 독립 대조. | 모든 원 학습 모델의 발화·화자·단어 오류 및 원 녹음별 원인 분해 |',
        '| B 공간 정보 | 동일 음성의 2/4/7채널, WOLF 14경기의 8채널 공간 통계, LOCATA의 실측 좌표·신호 복원 평가 | 학습된 표현 제거·재학습, 기하·SNR·잔향의 독립 효과 |',
        '| C 복구 상한 | 동일 초기 누락 301개와 5개 행동, 예측 ID/정답 ID 매칭을 각각 적용. LOCATA의 두 추출기도 음원 단위로 대조. | 일곱 완성 모델과 통제된 ASR의 공통 발화별 단어 복구 행렬 |',
        '| D 연산 | 실제 모델 연산 프로파일과 측정 실행시간으로 고정·휴리스틱·무작위·oracle 예산 정책을 비교한 제한된 실행 | 추정 발화 경계·격리 장비·전체 FLOPs를 갖춘 동일 예산 배포 조건 |',
        f'| E 훼손 | 기존에 검출한 발화의 커버리지 손실, LibriReplay 260녹음 중 경계 확정 147건의 단어 복구·훼손, 4단어 구절 8,252건의 출력 화자 귀속, 별도 128녹음의 경계 분석, RSL 실녹음 {rsl["recordings"]}개의 입력 레벨별 방향 채점 | 전체 코퍼스 단어 검증, 허위·중복·ID 오류·생성 artifact 분류와 calibration |',
        '',f"형식·출처 검증을 통과한 Figure는 {len(presentation['figures'])}개다. 각 Figure에 벡터 PDF/SVG, 300 DPI 이상 PNG, 영문 캡션과 원자료 CSV가 있다. 기본 테스트 기록은 `{tests}`이다.",
        '','[Evaluation Report PDF](evaluation_report.pdf) · [Research Observation Report PDF](research_observation_report.pdf) · [태스크·데이터셋별 실측 지표와 효율](../tables/measured_task_performance.csv) · [코퍼스별 평가 현황](../tables/baseline_dataset_availability.csv) · [요구 Figure 12종별 범위](../figures/requested_figure_status.json) · [장기 실행 감독 상태](../logs/serial_experiments/state.json) · [논문별 원 자료 탐색](../../docs/asset_search.md) · [미재현 항목](../../docs/remaining_reproduction_requirements.md)',
        '','4개 지정 데이터셋 외 AMI, VoxConverse, RSL2019, LOCATA 및 LibriReplay 원 녹음을 별도 조건으로 사용했다. 녹음 단위 분할과 원 화자·원 대본 재사용을 구분했다. 데이터셋·세션·참조가 다른 실험 수치를 모아 순위를 매기지 않았다.']
    lines+=['','## 동일 입력에서 확인한 수치','']
    support=Path('results/failure_analysis/notsofar_nsd_support/summary.json')
    if support.is_file():
        d=json.loads(support.read_text())
        g={v['reason']:v for v in d['stats'] if v['condition']=='All'}
        lines.append(f"- NOTSOFAR 공식 시험에서 초기 누락 {g['Recovered']['initially_missed']:,}개 발화·장치 사례 중 {g['Unmapped identity']['turn_devices']:,}개에는 대응 화자 ID가 없었고 {g['No selected window']['turn_devices']:,}개에서는 그 ID가 해당 시간에 선택된 적이 없었다. [발화별 디코더 입력 여부와 10 ms 시간 대조](../failure_analysis/notsofar_nsd_support/summary.json)")
    env=rsl_dir/'original_conditions/summary.json'
    if env.is_file():
        d=json.loads(env.read_text());v=next(r for r in d['matched'] if r['gain']=='raw' and r['tag']=='t4')
        lines.append(f"- RSL2019의 {v['matched_positions']}개 동일 방위·거리에서 원 음량으로 평가한 10도 방향 정확도는 장애물이 없을 때 {100*v['mean_clean']:.2f}%, 노트북이 있을 때 {100*v['mean_condition']:.2f}%였다. 위치별 차이는 {v['delta_pp']:+.2f}%p(95% 구간 {v['low_pp']:+.2f}~{v['high_pp']:+.2f})였다. 녹음별 노트북 각도·SNR은 미확인이다. [원 녹음 조건별 결과](../metrics/phasecoder_rsl_test/original_conditions/summary.json)")
    cross=Path('results/recovery_oracle/notsofar_sc_array/summary.json')
    if cross.is_file():
        d=json.loads(cross.read_text());best=max(d['actions'],key=lambda v:v['recovered'])
        lines.append(f"- 공식 NOTSOFAR {d['meetings']}회의에서 첫 장치의 예측 화자 ID를 유지했다. 처음 놓친 {d['missed']:,}발화 중 장치·처리 단계별 최선 고정 행동은 {best['recovered']:,}개, 세 행동의 발화별 정답 선택은 {d['oracle']:,}개를 복구했다. 최선 고정 행동을 모든 발화에 적용하면 기존 커버리지 {best['damaged']:,}개를 잃었다. [발화별 결과와 회의 단위 신뢰구간](../recovery_oracle/notsofar_sc_array/summary.json)")
    kd=ROOT/'mca_five_epoch_local_teacher/dev/failure_all'
    if (kd/'condition_effects.json').is_file():
        c=json.loads((kd/'condition_effects.json').read_text())
        v=json.loads((kd/'summary.json').read_text())
        lines.append(f"- LibriCSS 개발 여섯 녹음의 5 epoch 적응에 총 {c['total_training_s']/60:.2f}분이 들었다. DER은 {100*v['before_DER']:.2f}% → {100*v['after_DER']:.2f}%였고 녹음별로는 {c['worsened']}/6개가 악화됐다. 초기 누락 {v['initial_misses']}개 중 {v['recovered']}개를 복구했고 기존 포착 {v['covered_before']}개 중 {v['damaged']}개가 기준 아래로 떨어졌다. 상위 독립 개발 세션은 하나다. [조건별 전후 NIST 채점](../metrics/mca_five_epoch_local_teacher/dev/failure_all/condition_effects.json)")
    interaction=ROOT/'phasecoder_rsl_test/channel_subsets/gain_interaction/summary.json'
    if interaction.is_file():
        g=json.loads(interaction.read_text())['rows']
        tri=[r['common_peak'] for r in g if len(r['subset'])==3]
        full=next(r['common_peak'] for r in g if len(r['subset'])==4)
        lines.append(f"- RSL 공식 시험 80녹음의 동일 실제 프레임에 같은 입력 gain을 적용했을 때 PhaseCoder의 3채널 방향 정확도는 {100*min(tri):.2f}~{100*max(tri):.2f}%, 4채널은 {100*full:.2f}%였다. 이 물리 배열의 단일 음원 방위 평가다. [gain·마이크 구성별 원시 결과](../metrics/phasecoder_rsl_test/channel_subsets/gain_interaction/summary.json)")
    prefix=ROOT/'notsofar_verified_prefix/summary.json'
    if prefix.is_file():
        v=json.loads(prefix.read_text())
        c={row['profile']:row for row in v['conditions'] if row['metric']=='organizer tcpWER'}
        lines.append(f"- 재부팅 전에 저장한 NOTSOFAR 연속 전사 중 파일 내용과 해시를 확인한 {v['meetings']}회의의 {v['turns']:,}발화·{c['baseline']['words']:,}단어에서 주최 측 tcpWER은 TA {100*c['baseline']['rate']:.2f}%, EDA {100*c['eda_baseline']['rate']:.2f}%, 정답 발화 활동을 제공했을 때 {100*c['reference_activity']['rate']:.2f}%였다. 동일한 단어열에서 화자 배정만 바꿨다. [출력·분모·회의 bootstrap 구간](../metrics/notsofar_verified_prefix/summary.json)")
    gain=rsl_dir/'gain_whole/summary.json'
    if not gain.is_file():
        gain=rsl_dir/'gain_pre_reset36/summary.json'
    if gain.is_file():
        v=json.loads(gain.read_text())
        lo,hi=v['paired_recording_bootstrap_CI95']
        lines.append(f"- RSL 시험 디렉터리의 {v['recordings']}녹음·{v['frames']:,}개 활동 프레임에서 공통 입력 레벨 변경 시 10도 방향 정답이 {v['gained']}개 늘고 기존 정답 {v['lost']}개를 잃었다. 순변화는 {100*v['delta_accuracy']:+.2f}%p (녹음 bootstrap 95% 구간 {100*lo:+.2f}~{100*hi:+.2f}%p)였다. [조건별 원자료](../{gain.relative_to('results').as_posix()})")
    if eda:
        comp=json.loads((ROOT/'beyond_der_local/analysis_eda/summary.json').read_text())
        for d in comp['comparisons']:
            vals=d['paired_DER_difference']
            lines.append(f"- {d['dataset']}에서 150 epoch 로컬 TA를 같은 학습 조건의 EDA로 바꿨을 때 DER 변화는 {100*vals['value'][0]:+.2f}%p였다. 상위 세션 bootstrap 95% 구간은 {100*vals['ci_low'][0]:+.2f}~{100*vals['ci_high'][0]:+.2f}%p였다. 활동 커버리지를 회복한 발화는 {d['newly_covered']:,}개, 기존 커버리지를 잃은 발화는 {d['lost_coverage']:,}개였다.")
    lines+=['- LibriCSS 초기 누락 301개에서 다섯 행동의 합집합과 최선 고정 행동은 행동마다 정답 화자를 다시 매칭하면 159개와 150개, 예측 출력끼리 화자 ID를 정렬하면 각각 150개였다. 발화 활동의 복구이며 추가 단어 인식의 증거는 별도로 측정했다.',
            '- 원 NOTSOFAR 시뮬레이션 검증 3장면의 14개 타깃에서 동일한 7채널 MVDR의 평균 SI-SDR 변화는 6회 학습한 추정 마스크 −0.60 dB, 정답 마스크 +12.07 dB였다. 마스크를 정답으로 공급했을 때의 상한이다.']
    if (ROOT/'spatialnet_first_periodic_libricss/summary.json').is_file():
        first=json.loads((ROOT/'spatialnet_eight_updates_libricss/summary.json').read_text())
        periodic=json.loads((ROOT/'spatialnet_first_periodic_libricss/summary.json').read_text())
        lines.append(f"- LibriCSS 54녹음에서 첫 발화를 하나씩 골라 1,128단어를 원 BLSTM/Kaldi로 채점했다. 원 채널 WER {100*first['raw_WER']:.2f}%, 8회 업데이트 SpatialNet {100*first['separated_oracle_stream_WER']:.2f}%, 100회 업데이트 {100*periodic['separated_oracle_stream_WER']:.2f}%였다. 분리 출력을 선택할 때는 참조 전사를 사용했다.")
    if (ROOT/'beyond_der_ramc_repack/summary.json').exists():
        item=json.loads((ROOT/'beyond_der_ramc_repack/summary.json').read_text())
        lines.append(f"- MagicData-RAMC 공개 재배포본의 시험 대화 43개·모델/녹음 129조건은 NIST와 독립 채점했다. 원 배포본과 별도로 확인한 동일 음성 해시는 집계 당시 {len(item['independently_matched_publisher_audio'])}개였다.")
    if (ROOT/'ramc_official_member_identity/complete.json').exists():
        v=json.loads((ROOT/'ramc_official_member_identity/complete.json').read_text())
        lines.append(f"- 별도 원 배포 전체 아카이브 {v['compressed_bytes']:,}바이트를 확인했다. OpenSLR 시험 WAV {len(v['original_audio_sha256'])}개와 전사 {len(v['original_transcript_sha256'])}개가 실제 채점한 시험 전용 재배포본과 SHA256으로 일치했다. [공식 배포 파일별 확인](../metrics/ramc_official_member_identity/complete.json)")
    for block,name in [('ta','TA'),('eda','EDA')]:
        counts=ROOT/'ramc_reference_counts'/block/'summary.json'
        if counts.exists():
            v=json.loads(counts.read_text())
            g=[z for z in v['conditions'] if z['profile'] in ('baseline','eda_baseline')]
            event=next(z for z in g if z['reference']=='all annotation tracks')
            people=next(z for z in g if z['reference']=='identified participants')
            lines.append(f"- RAMC 43대화에서 로컬 {name} 기본형의 화자 수 MAE는 원 RTTM 3개 트랙 기준 {event['count_MAE']:.2f}명, 실제 참여자 2명 기준 {people['count_MAE']:.2f}명이었다. 화자 미지정 음향 이벤트 {v['unattributed_events']:,}개가 세 번째 트랙에 들어간다. [동일 출력의 두 참조 기준](../{counts.relative_to('results').as_posix()})")
    for cohort in ['first','all']:
        p=ROOT/'spatialnet_thousand_updates_libricss'/cohort/'summary.json'
        if p.exists():
            v=json.loads(p.read_text())['conditions']['all']
            lines.append(f"- SpatialNet-Small 1,000회 업데이트 시점에 {v['utterances']:,}개 시험 발화·{v['words']:,}단어를 채점했다. 원 채널 WER {100*v['raw_WER']:.2f}%, 참조 기반 스트림 선택 후 WER {100*v['separated_WER']:.2f}%, 완전 복구 {v['newly_exact']}개, 기존 완전 정답 훼손 {v['newly_damaged']}개였다.")
    demo=ROOT/'spatialnet_author_demos/summary.json'
    if demo.exists():
        a={r['action']:r for r in json.loads(demo.read_text())['scopes'] if r['scope']=='author_anchor' and r['split']=='test'}
        lines.append(f"- SpatialNet 저자가 공개한 7채널 혼합음 10개를 모두 원 발화와 대조했다. 공식 시험 분할에 속하는 {a['author_raw']['utterances']}개 예제·{a['author_raw']['words']}단어에서 공개 원 채널 WER {100*a['author_raw']['WER']:.2f}%, 공개 Small 출력 {100*a['small_oracle']['WER']:.2f}%, 공개 Large 출력 {100*a['large_oracle']['WER']:.2f}%였다. 모든 입력에 같은 인식기를 사용하고 분리 출력은 참조 전사로 선택했다. 저자가 선별한 중첩률 40% 조건의 예제다.")
    if (ROOT/'spatialnet_author_demos/attribution.json').exists():
        attrs=json.loads((ROOT/'spatialnet_author_demos/attribution.json').read_text())['results']
        parts=[f"{v['model']} {v['changed_streams']}개 중 {v['switched_with_extra_errors_and_other_exclusive']}개" for v in attrs if v['split']=='test']
        lines.append('- 신뢰도로 선택한 스트림과 참조 전사로 선택한 스트림이 다른 사례에서, 단어 오류가 늘고 다른 동시 화자에게만 있는 네 단어 구절이 관측된 건수는 '+', '.join(parts)+'였다. 부분 중첩 화자의 개별 구절 시각은 미확인이다. [구절별 전사 대조](../metrics/spatialnet_author_demos/phrase_support.jsonl)')
    if (ROOT/'spatialnet_demo_verification/summary.json').exists():
        voice=json.loads((ROOT/'spatialnet_demo_verification/summary.json').read_text())['cohorts']
        v={x['method']:x for x in voice if x['scope']=='author_anchor' and x['split']=='test' and x['guide']=='author_raw'}
        lines.append(f"- 같은 9개 시험 예제에서 원 혼합음과의 ECAPA 음색 유사도로 출력을 고르면 Small/Large의 목표 전사 단어 오류가 {v['small']['errors']}/{v['large']['errors']}개였다. 원 전사는 선택에 사용하지 않았고 발화 경계는 공급했다. [마이크·이전 등록 음성별 비교](../metrics/spatialnet_demo_verification/summary.json)")
    if (ROOT/'notsofar_timed_asr/test/summary.json').exists():
        d=json.loads((ROOT/'notsofar_timed_asr/test/summary.json').read_text())
        x={(r['profile'],r['metric']):r for r in d['conditions']}
        lines.append(f"- NOTSOFAR 시험 {d['meetings']}회의에서 동일한 한 마이크의 Kaldi 단어열과 실제 단어 시각을 사용했다. 시간 제약 tcpWER은 단일 스트림 {100*x['single_stream','tcpWER']['rate']:.2f}%, 로컬 TA {100*x['baseline','tcpWER']['rate']:.2f}%, 정답 활동으로 화자를 배정한 조건 {100*x['reference_activity','tcpWER']['rate']:.2f}%였다. [회의별 단어·화자 귀속](../metrics/notsofar_timed_asr/test/summary.json)")
    if (ROOT/'spatialnet_author_reverb/summary.json').exists():
        v=json.loads((ROOT/'spatialnet_author_reverb/summary.json').read_text())
        sr={(r['room'],r['action']):r['mean'] for r in v['results']}
        near=', '.join(f"{sr['near',k]:.2f}" for k in ['unp','small','large'])
        far=', '.join(f"{sr['far',k]:.2f}" for k in ['unp','small','large'])
        lines.append(f'- 저자 공개 REVERB 실녹음의 평균 SRMR은 원 채널, Small, Large 순으로 근거리 5건에서 {near}, 원거리 5건에서 {far}였다. 공식 검산 파일 10개의 점수표와 최대 절대 차이는 {v["challenge_max_abs_difference"]:.5f}였다. [개별 음원 실측](../metrics/spatialnet_author_reverb/scores.csv)')
    if replay:
        d=json.loads((ROOT/'patse_replay_transfer/summary.json').read_text())
        lines.append(f"- 화자 분리 LibriReplay 65대화·260녹음에서는 28회 감독 업데이트 PATSE의 경험적 위상 조건 cpWER이 {100*d['cpWER']:.2f}%였고 원 단일 출력 cpWER은 {100*d['raw_single_output_cpWER']:.2f}%였다. 처리한 타깃 스트림은 616개다. 두 출력 조건의 화자 용량이 다르며 원 논문의 완전 학습 성능은 미확인이다.")
    if (ROOT/'replay_processing_budget/summary.json').is_file():
        d=json.loads((ROOT/'replay_processing_budget/summary.json').read_text())
        lines.append(f"- 같은 260개 녹음 중 모든 대상 화자를 재처리하면 cpWER 오류가 줄어든 녹음은 {d['improved']}개, 늘어난 녹음은 {d['harmed']}개, 동률은 {d['tied']}개였다. 전체 재처리에 추가 단계시간 {d['full_extra_stage_seconds']/60:.1f}분을 사용했다. 예산별 실제 측정 비용 replay는 [정책별 원자료](../metrics/replay_processing_budget/policies.csv)에 있다.")
    if physical:
        for d in pairs:
            oracle={row['method']:row['saved_errors'] for row in d['full_budget']}
            diff=oracle['Oracle both']-max(oracle['Oracle geometry'],oracle['Oracle empirical'])
            lines.append(f"- LibriReplay 중첩률 {d['condition']} 구간의 {d['dialogues']}대화·{d['recordings']}녹음에서 원 채널/실측 지연/수식 7의 cpWER은 {100*d['raw_cpWER']:.2f}%/{100*d['empirical_cpWER']:.2f}%/{100*d['geometry_cpWER']:.2f}%였다. 최대 측정 예산에서 참조 기반 우회를 두 경우 모두 허용하면, 두 방식을 선택 가능한 상한은 좋은 단일 방식의 상한보다 {diff}단어 오류를 더 줄였다.")
    if live:
        d=json.loads((ROOT/'spatialnet_selective_asr/summary.json').read_text());v=d['measured']
        lines.append(f"- 개발 544발화에서 고정한 Kaldi confidence로 별도 LibriCSS 시험 54발화 중 {d['triggered']}개를 실제 재처리했다. 단어 오류는 원 {d['raw_errors']}개에서 선택 후 {d['errors']}개로 바뀌었다(분모 {d['words']}단어). 원 세그먼트 경계를 공급했고 화자·출력 선택에는 전사를 사용하지 않았다. CPU에서 후보 검출부터 전사 저장까지 {v['whole_wall_s']:.1f}초(RTF {v['cohort_RTF']:.3f})가 걸렸다.")
    if (ROOT/'replay_verified_words/summary.json').is_file():
        d=json.loads((ROOT/'replay_verified_words/summary.json').read_text())
        z=next(r for r in d['conditions'] if r['scope']=='all' and r['clock_s']==d['primary_clock_s'])
        lines.append(f"- 검증한 원 발화·배치 {z['all_instances']}개 중 양쪽 출력의 경계가 명확했던 {z['unambiguous_instances']}개에서 이전 오답 {z['initially_inexact']}개 중 {z['recoveries']}개를 정확히 복구했고, 이전 정답 {z['initially_exact']}개 중 {z['damaged']}개를 훼손했다. 경계가 불명확한 사례까지 외삽할 수 없다.")
    lines+=['','[EDA/TA 발화별 대조](../metrics/beyond_der_local/analysis_eda/) · [NIST 대조](../metrics/beyond_der_local/nist_all_local/summary.json) · [같은 발화의 예측 화자 ID 정렬](../metrics/libricss_joint_failure/estimated_alignment_summary.json) · [원 공간 마스크 대조](../metrics/mca_original_simulation/spatial_oracle/summary.json)']
    if (ROOT/'spatialnet_representation_ablation/figure.json').exists():
        d=json.loads((ROOT/'spatialnet_representation_ablation/summary.json').read_text())
        fit={r['representation']:r for r in d['probes'] if r['readout']=='refit'}
        gain=next(r for r in d['acoustic'] if r['action']=='remove_ILD')
        lines.append(f"- SpatialNet 1,000회 모델의 7채널 검증 {fit['full']['n']:,}프레임에서 ILD 제거 후 재학습한 선형 판독기의 화자 수 정확도는 {100*fit['full']['accuracy']:.2f}%에서 {100*fit['remove_ILD']['accuracy']:.2f}%로 변했다. 2출력 이내 {gain['targets']}개 참조 음원의 SI-SDR 변화는 {gain['delta_vs_intact']:+.2f} dB였다. [대응 그림](../figures/spatialnet_frozen_cue_ablation.pdf)")
    if (ROOT/'speaker_channel_choice/summary.json').exists():
        d=json.loads((ROOT/'speaker_channel_choice/summary.json').read_text())
        r={x['level']:x for x in d['profiles']}
        lines.append(f"- LibriCSS 시험 초기 누락 301발화 중 녹음별 최적 채널은 {r['recording_oracle']['recoveries']}개, 같은 녹음에서 화자별 선택을 허용하면 {r['recording_speaker_oracle']['recoveries']}개를 복구했다. 두 값은 GT를 사용하는 활동 복구 상한이다. [발화별 근거](../metrics/speaker_channel_choice/turn_decisions.csv.gz)")
    if (ROOT/'speaker_channel_budget/summary.json').exists():
        d=json.loads((ROOT/'speaker_channel_budget/summary.json').read_text())['full_budget']
        lines.append(f"- 동일한 최대 연산 예산에서 고정 채널·녹음별·화자별·발화별 선택 상한은 각각 {d['fixed']}, {d['dynamic']}, {d['recording_speaker']}, {d['utterance']}개였다. 각 채널 조합의 전체 녹음 비용을 한 번씩 과금했다. [예산별 연산 비용과 훼손](../metrics/speaker_channel_budget/budgets.csv)")
    linked=ROOT/'notsofar_device_identity/summary.json'
    if linked.is_file():
        d=json.loads(linked.read_text())
        pair={r['identity']:r for r in d['all_conditions'] if r['profile']=='hybrid_alpha2'}
        x=pair['predicted']
        lines.append(f"- NOTSOFAR 공식 시험 {d['meetings']}회의 양쪽 장치에서 활동을 채점했다. Hybrid TA α=2의 Plaza 누락 {x['missed']:,}개 중 Rockfall이 복구한 발화는 장치별 정답 재매칭 시 {pair['independent']['recovered']}개, 예측 화자끼리 연결할 때 {x['recovered']}개였다. 후자에서 입력을 일괄 변경하면 기존에 절반 이상 포착한 {x['covered']:,}개 중 {x['damaged']:,}개가 그 기준 아래로 떨어졌다. [발화별 대조](../metrics/notsofar_device_identity/summary.json)")
    for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
        f=ROOT/'notsofar_native_whisper'/cohort/'summary.json'
        if not f.is_file():continue
        d=json.loads(f.read_text());rr={r['profile']:r for r in d['conditions'] if r['metric']=='organizer tcpWER'}
        lines.append(f"- NOTSOFAR 공식 Whisper Large-v3 {cohort}의 {d['meetings']}회의·{d['devices']}장치에서 단일 스트림 tcpWER {100*rr['single_stream']['rate']:.2f}%, 정답 화자 활동으로 단어를 배정하면 {100*rr['reference_activity']['rate']:.2f}%였다. [공식 채점](../{f.relative_to('results').as_posix()})")
        sc=ROOT/'notsofar_challenge_sc_nsd'/cohort/'summary.json'
        if sc.is_file():
            v=json.loads(sc.read_text());m={r['profile']:r for r in v['profiles']}
            lines.append(f"- 동일한 {cohort}에서 선행 SC 초기화와 추정 SC→NSD의 tcpWER은 {100*m['spectral_clustering']['organizer_tcpWER']:.2f}%와 {100*m['SC_initialized_NSD']['organizer_tcpWER']:.2f}%였다. 마이크·체크포인트·분모를 기록했다. [단계별 결과](../metrics/notsofar_challenge_sc_nsd/{cohort}/summary.json)")
            spatial=ROOT/'notsofar_challenge_nsd_spatial'/cohort/'summary.json'
            if spatial.is_file():
                w=json.loads(spatial.read_text());nsd=m['SC_initialized_NSD']
                lines.append(f"- 같은 {w['reference_words']:,}단어·{w['meetings']}회의에서 NSD 다음에 7채널 WPE/cACGMM과 MCA 공간 활동 수식을 적용했다. DER은 {100*nsd['DER']:.2f}%에서 {100*w['DER']:.2f}%로, 주최 측 tcpWER은 {100*nsd['organizer_tcpWER']:.2f}%에서 {100*w['organizer_tcpWER']:.2f}%로 바뀌었다. 두 장치의 중복 녹음은 하나의 독립 회의로 집계했다. [공간 처리 근거](../metrics/notsofar_challenge_nsd_spatial/{cohort}/summary.json)")
        kd=ROOT/'notsofar_device_adaptation'/cohort/'KD.json'
        if kd.is_file():
            ks=json.loads(kd.read_text());rs=ks['rows']
            lines.append(f"- {cohort} 원 장치 {ks['adapted_devices']}개에서 별도로 학습한 교사 모델로 5회 적응 학습을 마쳤다. 초기 누락 {sum(t['misses'] for t in rs)}개 중 {sum(t['recovered'] for t in rs)}개를 복구했고, 기존에 포착한 {sum(t['covered'] for t in rs)}개 중 {sum(t['damaged'] for t in rs)}개가 절반 미만으로 떨어졌다. [장치별 학습·채점 기록](../{kd.relative_to('results').as_posix()})")
        joint=Path('results/recovery_oracle/notsofar_native_actions')/cohort/'summary.json'
        if joint.is_file():
            v=json.loads(joint.read_text())
            lines.append(f"- 같은 음성·화자 ID에서 15가지 처리를 발화별로 대조했다. {cohort}의 초기 누락 {v['initially_missed']}개 중 정답을 보고 처리를 고르는 상한은 {v['any_action']}개였다. 개발에서 선택한 고정 처리보다 {v['oracle_gap_vs_dev_recoveries']}개를 추가로 복구했고, 활동과 함께 모든 참조 단어를 새로 포착한 경우는 {v['any_with_all_ref_words_gained']}개였다. [발화별 활동·단어 대조](../{joint.relative_to('results').as_posix()})")
        separated=ROOT/'notsofar_adapted_separation'/cohort/'summary.json'
        if separated.is_file():
            rows=json.loads(separated.read_text())['rows']
            words=sum(r['reference_words'] for r in rows)
            if words:
                lines.append(f"- {cohort}의 같은 {words:,}개 참조 단어에서 7채널 MVDR의 각 출력 음성을 Large-v3로 다시 인식했다. 적응 NSD로 화자만 배정한 원 마이크와 비교한 tcpWER은 {100*sum(r['raw_errors'] for r in rows)/words:.2f}% → {100*sum(r['enhanced_errors'] for r in rows)/words:.2f}%였다. 고정 화자 ID에서 모든 단어를 새로 맞힌 발화·장치 조합은 {sum(r['newly_all_words'] for r in rows)}개, 기존 정답에서 단어를 잃은 조합은 {sum(r['damaged_all_words'] for r in rows)}개였다. MC 분리기의 감독 학습은 6회 업데이트다. [분리 음성 재인식 기록](../{separated.relative_to('results').as_posix()})")
        later=ROOT/'notsofar_joint_checkpoint'/cohort/'summary.json'
        if later.is_file():
            v=json.loads(later.read_text());rr=v['rows'];words=sum(r['words'] for r in rr)
            rates=' / '.join(f"{100*sum(r[k] for r in rr)/words:.2f}%" for k in ['raw_errors','early_errors','joint_errors'])
            lines.append(f"- {cohort} 동일한 참조 {words:,}단어에 대한 원 마이크 / 6회 MC / 20 epoch 공동학습 MC의 재인식 tcpWER은 {rates}였다. 원 마이크에서 빠졌던 단어를 모두 맞힌 발화·장치 조합 중 이전 MC만 성공한 경우 {sum(r['unique_early'] for r in rr)}개, 공동학습 MC만 성공한 경우 {sum(r['unique_joint'] for r in rr)}개를 확인했다. 두 MC의 attention head 수와 학습 조건은 다르다. [동일 발화별 채점](../{later.relative_to('results').as_posix()})")
    near=Path('data_external/mca_near_field');rendered=ROOT/'mca_near_field'
    if (near/'schedule.json').is_file() and (rendered/'first_room.json').is_file():
        v=json.loads((near/'schedule.json').read_text());p=next(rendered/n for n in ('rendered_all.json','rendered_at_budget.json','round_0000.json','first_room.json') if (rendered/n).is_file());r=json.loads(p.read_text())
        lines.append(f"- 학습 분할의 실제 착용 마이크 발화와 USTC 공개 스크립트로 {v['rooms']:,}개 방·{v['scheduled_hours']:.3f}시간의 입력·시간표를 만들었다. 그중 7채널 파형과 모든 화자의 early image를 실제 생성해 해시로 저장한 범위는 {r['rooms']:,}개 방·{r['samples']/16000:,.2f}초다. 원 논문의 NF-Sim 구성은 공개 여부를 확인할 수 없었다. [실제 렌더링 기록](../{p.relative_to('results').as_posix()})")
    roster=Path('data_external/mca_joint_context/inventory/summary.json')
    wear=Path('results/failure_analysis/notsofar_wearer_reference/test/scores_first_pair/summary.json')
    if wear.is_file():
        v=json.loads(wear.read_text());groups=[g for g in v['groups'] if g['input']=='enhanced']
        counts=[(sum(g['own_above_all_other'] for g in groups if g['insertion']==b),sum(g['tokens'] for g in groups if g['insertion']==b)) for b in (True,False)]
        lines.append(f"- 한 시험 회의의 두 장치에서 원 착용 마이크를 사후 대조했다. 분리 음성의 해당 단어와 가장 높은 상관을 보인 마이크가 배정된 화자의 마이크였던 경우는 삽입 단어 {counts[0][0]:,}/{counts[0][1]:,}건, 나머지 인식 단어 {counts[1][0]:,}/{counts[1][1]:,}건이었다. 착용 마이크에도 다른 음성이 유입되며 나머지 단어에는 치환 오류가 포함된다. [화자별 물리 음향 대조](../{wear.relative_to('results').as_posix()})")
    long=ROOT/'mca_joint_long_context/source_evaluation.json'
    if long.is_file():
        v=json.loads(long.read_text());pair=v['comparisons'][-1]
        lines.append(f"- MCA 3초·12.8초 공동학습 모델을 동일한 12.8초 원본 검증 입력으로 비교했다. {v['scenes']}개 장면에서 {v['targets']}개 활성 소스에 대해 긴 창 학습의 SI-SDR 차이는 {pair['mean']:+.3f} dB였고 장면 단위 95% 구간은 [{pair['ci_low']:+.3f}, {pair['ci_high']:+.3f}] dB였다. 두 설정은 창당 감독 음성량이 다르다. [소스별 결과](../tables/mca_joint_window_training_quality.csv)")
    if roster.is_file():
        v=json.loads(roster.read_text());tr=v['splits']['train'];va=v['splits']['val']
        lines.append(f"- 공식 시뮬레이션 전체 {len(v['shard_receipts'])}개 TAR의 원본 발화 목록을 확인했다. 학습 {tr['scenes']:,}장면({tr['hours']:.2f}시간), 검증 {va['scenes']:,}장면({va['hours']:.2f}시간)이며 두 분할의 장면 ID 교집합은 {len(v['scene_ids_in_both_splits'])}개다. 이 시간은 각 원본 목록의 샘플 수를 16 kHz로 환산한 값이다. [장면별 원본 목록](../../data_external/mca_joint_context/inventory/original_scenes.csv)")
    nf=ROOT/'mca_joint_near_field/source_evaluation.json'
    if nf.is_file():
        v=json.loads(nf.read_text());q=v['contrast']
        lines.append(f"- 원 훈련 창 12개 중 6개를 착용 마이크 기반 7채널 합성 방으로 바꿔 240회 공동학습했다. 두 설정의 동일 검증 소스 {v['targets']}개에서 SI-SDR 차이는 {q['mean']:+.4f} dB, 장면 bootstrap 95% 구간은 [{q['ci_low']:+.4f}, {q['ci_high']:+.4f}] dB였다. [실제 학습과 소스별 비교](../tables/mca_near_field_training_sources.csv)")
    source_eval=ROOT/'mca_joint_original_crops/source_evaluation.json'
    if source_eval.is_file():
        v=json.loads(source_eval.read_text());z=v['comparisons'][0];g=v['phase_means']
        lines.append(f"- MCA 공동학습과 동일 구조의 초기화를 {v['scenes']}개 미학습 장면의 {v['targets']}개 소스에서 대조했다. 원 채널 대비 SI-SDR 이득은 {g['initial']:+.3f} → {g['trained']:+.3f} dB였다. 두 조건 간 차이는 {z['mean']:+.2f} dB, 장면 단위 95% bootstrap 구간은 [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}] dB였다. 이 실험에서는 실제 분리된 음성을 enrollment에 사용했다. [소스별 대응표](../tables/mca_joint_training_heldout_sources.csv)")
    for phase in ['all','available_pair']:
        ami=ROOT/'beyond_der_ami_eda'/phase/'summary.json'
        if ami.is_file():
            rows=json.loads(ami.read_text())['rows']
            lines.append(f"- 원 AMI 시험 {rows[0]['meetings']}개 회의에서 로컬 150 epoch TA와 EDA를 같은 입력으로 평가했다. "+' · '.join(f"{r['channel']}의 DER {100*r['TA_DER']:.2f}% → {100*r['EDA_DER']:.2f}%" for r in rows)+f". 중첩 구간과 false alarm을 포함하며 모든 장치를 NIST로 교차 검증했다. [AMI 장치별 결과](../{ami.relative_to('results').as_posix()})")
            break
    mcdev=ROOT/'mcorec_development_diarization/summary.json'
    if mcdev.is_file():
        d=json.loads(mcdev.read_text());rows=d['profiles']
        lines.append(f"- MCoRec 모노 개발 분할 {d['recordings']}개 회의에 대해 네 모델의 NIST 채점을 마쳤다. 기준 TA DER은 {100*rows[0]['DER']:.2f}%, EDA는 {100*rows[-1]['DER']:.2f}%였다. 체크포인트 선택에 쓰인 개발 분할의 진단이며, 시험 67개 회의에는 구간 정답이 없다. [회의별 원자료](../metrics/mcorec_development_diarization/sessions.csv)")
    demo=ROOT/'patse_author_activity/summary.json'
    if demo.is_file():
        v=json.loads(demo.read_text());r=next(x for x in v['stats'] if x['method']=='PATSE')
        lines.append(f"- TEIDAN 공개 4채널 녹음 {v['common_seconds']:.3f}초와 저자 방법 5종의 출력 15개를 대조했다. PATSE에서 복수 출력이 동시에 VAD 양성이었던 시간 비율은 {100*(r['active_2_s']+r['active_3_s'])/v['common_seconds']:.1f}%였다. 공개 페이지의 화자 표기와 파일명 A·C 순서 차이를 보존했다. 독립 화자 구간 정답이 없어 이 비율만으로 누락이나 누화를 판단할 수 없다. [원본 출력별 상태](../tables/patse_author_activity.csv)")
    concurrency=Path('results/failure_analysis/beyond_der_ami_concurrency/summary.json')
    if concurrency.is_file():
        v=json.loads(concurrency.read_text());rows=[x for x in v['conditions'] if x['profile']=='baseline' and x['channel']=='Array1-01']
        whole=next(x for x in rows if x['scope']=='all');exact=next(x for x in rows if x['scope']=='exact roster')
        lines.append(f"- AMI 원거리 마이크에서 TA의 오검출 화자 시간 중 {100*whole['solo_fraction_of_FA']:.1f}%가 실제 1인 발화 중에 발생했다. 회의 전체 화자 수를 맞힌 {exact['meetings']}개 회의에서도 실제 단독 발화 시간의 {100*exact['solo_reported_overlap_s']/exact['true_solo_s']:.1f}%에 복수 화자가 활성화됐다. 모든 미검출·오검출·혼동 시간 합계를 기존 채점과 대조했다. [조건별 수치와 구간](../tables/ami_false_alarm_by_concurrency.csv)")
    if Path('results/logs/hour_scale_training_policy.json').is_file():
        lines+=['','## 학습시간과 실행 범위','','7개 논문의 학습·미세조정·추론 시간을 원문과 대조했다. SpatialNet의 저자 LibriCSS 종료 epoch는 미확인이다. 독립적인 Small 첫 전체 epoch를 원 20,000개 혼합·배치 2·10,000회 업데이트와 개발 544발화 평가로 등록했다. 완료 여부는 학습·채점 기록으로 집계한다. 두 100만 업데이트 장기 훈련은 보류한다. [논문별 근거와 실측](../../docs/training_time_audit_ko.md)']
        if (ROOT/'spatialnet_training_timing/summary.json').is_file():
            w=json.loads((ROOT/'spatialnet_training_timing/summary.json').read_text())['groups'][0]
            lines.append(f"- Small의 한 학습 프로세스에서 연속 {w['updates']:,}회 업데이트에 {w['wall_seconds']/60:.2f}분이 걸렸다. [101개 연속 구간](../tables/spatialnet_training_intervals.csv)")
        if (ROOT/'mca_joint_near_field/training.json').is_file():
            lines.append('- MCA 12.8초·240회 근접 음원 교체 실험의 학습·검증은 132.70초에 끝났다. [학습 로그](../metrics/mca_joint_near_field/training.json)')
    word_ids=Path('results/recovery_oracle/notsofar_fixed_word_identity/summary.json')
    if word_ids.is_file():
        d=json.loads(word_ids.read_text());base,strict=d['rules']
        lines.append(f"- NOTSOFAR 시험 {d['meetings']}개 회의의 같은 {d['timed_words']:,}개 정답 단어를 사용했다. 추정 화자가 지정되지 않은 단어 스트림에 대한 정답 화자 배정을 제외하면, 기준 TA에서 발화 내 모든 단어가 화자까지 일치한 발화가 {base['initially_covered']}개에서 {strict['initially_covered']}개로 줄었다. 삽입 오류와 화자 무배정 단어의 원래 시각을 보존했다. [발화별 성공·오류](../recovery_oracle/notsofar_fixed_word_identity/summary.json)")
    if Path('results/logs/host_incident_20261122/boot_audit.json').exists():
        lines+=['','## 실행 중단과 복구','','11월 22일 시스템 전체 메모리 고갈로 커널 패닉이 발생했다. 단일 실험 서비스에서 가용 메모리를 감시하고 24 GiB 상한 아래 영수증 단위로 재개한다. [EFI 원인과 복구 범위](../../docs/host_recovery.md) · [실시간 단계](../logs/serial_experiments/state.json)']
    lines+=['','[7개 모델 × 실험 A–E의 35가지 조합별 근거·미측정 항목](../tables/baseline_experiment_coverage.csv) · [요구사항별 실측 자료 및 미재현 항목](../tables/requirement_evidence.csv)']
    OUT.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
