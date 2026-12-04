"""Extend per-experiment narratives only when the underlying measured table exists."""
import json

def add_measured_findings(fixed, read, out, pd):
    def available(i,path):
        f=out(i)/path
        if not f.is_file() or f.stat().st_size<7:return pd.DataFrame()
        return read(i,path)
    def add(i,s):
        fixed[i]+=' '+s
    decomposition=available(0,'mapping_condition_decomposition.csv')
    if len(decomposition):
        delta=decomposition[(decomposition.model=='Qwen')&(decomposition.group=='linguistic')&(decomposition.comparison=='all')].set_index('definition')
        remap=delta.loc['subset remapping']
        text=f"Qwen의 언어 모호 그룹과 전체를 비교하면 회의 전체에서 고정한 순열에서는 {delta.loc['whole_map','delta_pp']:+.2f}%p, 그룹 안에서 다시 맞춘 DER에서는 {delta.loc['refit_map','delta_pp']:+.2f}%p다. 순열 재추정 자체의 차이는 {remap.delta_pp:+.2f}%p [{remap.low:.2f}, {remap.high:.2f}]였다."
        add(0,text);add(4,text)
    overlap=available(1,'C_new_overlap_with_B.csv')
    sensitivity=available(7,'cluster_sensitivity.csv')
    if len(overlap) and len(sensitivity):
        row=overlap[overlap.criterion.eq('identical roster')].iloc[0]
        r=sensitivity[sensitivity.population.eq('C-new')&sensitivity.cluster.eq('room')].iloc[0]
        cluster=sensitivity[sensitivity.population.eq('B')&sensitivity.cluster.eq('alias_component')].iloc[0]
        add(1,f"C-new의 {int(row.population_meetings)}개 회의 중 {int(row.meetings)}개의 등록 화자 명단이 B에 이미 등장했고 모든 회의실도 B와 겹쳤다. 공식 평가 B의 회의들을 공유 화자 별칭으로 연결하면 독립 연결 집합은 {int(cluster.clusters)}개다.")
        add(11,f"C-new에서 회의실 {int(r.clusters)}개를 단위로 재표집한 균등 S/V의 순개선은 {r.point:.2f}%p [{r.low:.2f}, {r.high:.2f}]다. B와 C-new는 모두 정책을 학습·설정한 13개 회의와 방 및 화자 별칭이 겹치지 않았다. 두 평가 집합끼리는 방과 명단을 공유하므로 별개의 화자 집단에 대한 두 번의 검증으로 셀 수 없다.")
    t=available(2,'paired_dose_contrasts.csv')
    if len(t):
        for r in t[(t.axis=='count') & (t.dose.astype(str)=='3') & (t.model=='Qwen')].itertuples():
            add(2,f"{r.dataset}의 같은 표적·시드·실행 출처를 짝지은 Qwen 1→3개 등록에서 {int(r.targets)}개 표적({int(r.meetings)}개 회의)의 순개선은 {r.net_pp:+.2f}%p였다. 등록량별로 완료된 공통 표본 수가 다르다.")
    t=available(1,'raw_vs_selected_ambiguity.csv')
    if len(t):
        x=t[t.group.eq('excluded')&t.variable.eq('linguistic_ambiguity_score')].iloc[0]
        if x.defined:
            add(1,f"제외된 {x.total:,}개 중 두 인코더 점수를 정의할 수 있었던 발화는 {int(x.defined):,}개였다. 나머지는 추정값을 넣지 않았다.")
    t=available(3,'fresh_paired_context_metrics.csv')
    for m in ['Qwen','Astra']:
        s=t[t.model.eq(m)&t.panel.eq('all_six_contexts')&t.cohort.eq('official')&t.condition.eq('ctx0')] if len(t) else t
        if len(s):
            r=s.iloc[0];add(3,f"{m}의 여섯 조건이 모두 끝난 공식 평가 {int(r.n)}개에서 문맥 0개와 같은 실행의 10개 간 SAE 차이는 {r.delta_pp:+.2f}%p [{r.low:.2f}, {r.high:.2f}]였다.")
    t=available(3,'baseline_rerun_agreement.csv')
    if len(t):
        s=t[t.model.eq('Qwen')];add(3,f"확장 문맥용 런타임에서 동일 10턴 프롬프트를 다시 실행하자 Qwen 표적 {s.n.sum()}개 중 {s.changes.sum()}개의 출력 ID가 보관본과 달랐다. 새 문맥 효과는 새 10턴 대조군에 짝지었다.")
    t=available(3,'context_model_interaction.csv')
    if len(t):
        r=t[t.population.eq('eval_set')&t.condition.eq('ctx0')]
        if len(r):
            x=r.iloc[0];add(3,f"양쪽에서 여섯 문맥이 모두 완료되고 실제 입력 해시를 대조한 동일 공식 평가 {int(x.n)}개에서 10턴→0턴의 SAE 변화는 Qwen {x.qwen_delta_pp:+.2f}%p, Astra {x.astra_delta_pp:+.2f}%p, 변화의 차이는 {x.qwen_minus_astra_delta_pp:+.2f}%p [{x.qwen_minus_astra_low:.2f}, {x.qwen_minus_astra_high:.2f}]였다. 회의당 한 표적의 비교다.")
    t=available(3,'original_command_agreement.csv')
    if len(t):
        r=t[t.split.eq('all')].iloc[0];add(3,f"원래 1,024-token·8-thread 옵션 및 행 순서로 재실행한 {int(r.n)}개에서 {int(r.changed)}개 ID가 달랐다. 원본 파일은 해시가 일치한다.")
    t=available(3,'validation_selected_prompts.csv')
    if len(t):
        for r in t[t.selected.notna()].itertuples():
            if hasattr(r,'eval_n'):
                add(3,f"개발 회의의 고정 12키로 {r.model}의 {r.selected}를 선택했다. 같은 공식 평가 {int(r.eval_n)}개에서 원 10턴 대비 SAE 순감소는 {r.net_pp:+.2f}%p [{r.net_low:.2f}, {r.net_high:.2f}]다.")
    t=available(5,'ami_posture_within_speaker.csv')
    if len(t):
        sit=t[t.annotation.eq('sit')];stand=t[t.annotation.eq('stand_whiteboard')]
        add(5,f"AMI ES2008a에서 두 자세가 모두 주석된 같은 두 화자를 비교했다. 앉은 발화 {sit.samples.sum()}개 중 공간 오류 {sit.spatial_errors.sum()}개, 화이트보드 앞에 선 발화 {stand.samples.sum()}개 중 {stand.spatial_errors.sum()}개였다. 두 화자의 등록 방향 대비 중앙 각도 차이는 앉았을 때 각각 약 3°, 보드 앞에서 136°·156°였다. 자세는 독립 영상 주석이고 모집단은 한 회의다.")
    t=available(5,'measured_rir_decisions.csv')
    if len(t):
        g=t[t.swapped];h=t[~t.swapped];add(5,f"별도 측정 RIR 합성은 건조 음성 16명, 명목 RT60 0.16·0.36·0.61초 및 1·2m에서 고정 좌석 {len(h)}개 중 {h.identity_error.sum()}오류, 좌석 교환 {len(g)}개 중 {g.identity_error.sum()}오류였다. 교환 조건에서 방향 오차 5° 이내인데 신원을 틀린 경우가 {(g.identity_error & g.angle_error_deg.le(5)).sum()}개였다.")
    t=available(5,'locata_tracked_summary.csv')
    if len(t):
        h=t[t.sources.gt(1)];add(5,f"실녹음 LOCATA 다중 음원 {len(h)}개 녹음의 엄격 단독 활성 0.25초 창 {h.windows.sum()}개에서 독립 광학 좌석에 가장 가까운 음원을 {h.seat_errors.sum()}번 잘못 지정했다. 사람 이동이 없는 스피커 재생 조건이다.")
    t=available(6,'embedding_stability.csv')
    if len(t):
        a=t[t.seconds.eq(.25)].iloc[0];b=t[t.seconds.eq(4)].iloc[0]
        add(6,f"동일 원 발화의 세 crop 위치 사이 평균 cosine은 0.25초 {a.between_positions:.3f} [{a.between_positions_low:.3f}, {a.between_positions_high:.3f}], 4초 {b.between_positions:.3f} [{b.between_positions_low:.3f}, {b.between_positions_high:.3f}]였다.")
    t=available(6,'encoder_replication.csv')
    if len(t):
        r=t[t.split.eq('A')&t.group.eq('WeSpeaker short minus remaining')].iloc[0]
        add(6,f"같은 등록·902개 채널 0 파형의 WeSpeaker ResNet34에서도 짧은 발화 대 나머지 SAE 차이는 {r.short_gap:+.2f}%p [{r.short_gap_low:.2f}, {r.short_gap_high:.2f}]였다.")
    t=available(8,'short_speaker_cluster_sensitivity.csv')
    if len(t):
        r=t[t.dataset.eq('AMI')&t.cluster_unit.eq('any transitive shared person')].iloc[0]
        add(8,f"AMI에서 화자를 공유하는 회의를 묶은 {int(r.clusters)}개 그룹의 bootstrap CI는 [{r.low:.2f}, {r.high:.2f}]%p다. ICSI 12회는 화자 공유로 모두 연결되어 그 방법의 독립 그룹 CI가 정의되지 않았다.")
    t=available(8,'wolf_manual/metrics.csv')
    if len(t):
        h=t[t.condition.eq('all')].set_index('model');add(8,f"WOLF 수동 주석의 단독 발화 {int(h.loc['Acoustic','samples'])}개에서 ECAPA는 {int(h.loc['Acoustic','errors'])}개, 기하를 쓰지 않는 등록 위상 특성은 {int(h.loc['phase_profile','errors'])}개를 틀렸다. 수동 주석 1분보다 앞선 헤드셋 추정 등록이며 L 전사는 없다.")
    t=available(8,'earnings16/metrics.csv')
    if len(t):
        x=t[t.panel.eq('whole_turn_one_prior_turn')&t.cohort.eq('already enrolled')&((t.method=='ECAPA')|(t.method.isin(['Qwen','Qwen4Q']))|((t.method=='phase channel index spread')&(t.k==16)))]
        counts=', '.join(f'{r.method} {int(r.errors)}/{int(r.n)}' for r in x.itertuples())
        add(8,'별도 Earnings-21 실물 UMA-16 재생에서 전사·재생 정렬을 확인한 원 발언은 19개(10명)다. 과거 완결 발언 하나로 등록한 기존 화자의 오류 수는 '+counts+'다. 기하 기반 절대 DOA와 독립적인 녹음 CI는 없다.')
        y=t[t.panel.eq('one_second_three_prior_windows')&t.cohort.eq('all 10 enrolled')&t.method.eq('ECAPA')]
        if len(y):
            r=y.iloc[0]
            add(9,f"Earnings-21 실물 녹음에서 10명이 전부 1초 창 3개씩 등록된 뒤의 {int(r.n)}창에는 실제로 {int(r.target_voices)}명만 발언했다. 각 창은 RTTM에 따른 단일 화자이며, 등록과 같은 원 발언/별도 원 발언을 분리했다.")
            whole=t[t.cohort.eq('already enrolled')&t.panel.eq('one_second_three_prior_windows')&t.method.eq('phase channel index spread')].set_index('k')
            if {2,16}<=set(whole.index):
                add(13,f"10명의 원 음성을 각자 고정 출력 장치 하나로 재생한 Earnings 녹음에서, 분산 인덱스 2채널과 16채널의 위상 프로파일은 각각 {int(whole.loc[2,'errors'])}/{int(whole.loc[2,'n'])}, {int(whole.loc[16,'errors'])}/{int(whole.loc[16,'n'])} 오류였다. 사람 목소리와 장치·방의 음향 응답이 함께 바뀌므로 이 결과는 고정 출력 조건에 해당한다.")
            add(13,'이 두 번째 실물 16채널 녹음에서는 마이크 좌표가 독립 검증되지 않아 채널 번호와 쌍별 위상 프로파일로 재분석했다. 소스는 역할이 정해진 단일 실적발표 통화다. 채널 수별 복구·신규 오류는 E08 earnings16/channel_recovery.csv에 기록했다.')
    t=available(9,'wolf_twelve/coverage.csv')
    if len(t):
        add(9,f"실제 12인인 WOLF 그룹의 녹음 4개에서 첫 10분에 12명 모두 3개 참고를 갖춘 녹음은 {t.all_members_enrolled.sum()}개였다. 사전 표집된 {t.selected.sum()}개에는 독립 헤드셋 추정 라벨만 있다.")
    t=available(9,'wolf_twelve/metrics.csv')
    if len(t):
        all_rows=t[(t.game=='all')&(t.category=='all')].set_index('model')
        a=all_rows.loc['Acoustic'];s=all_rows.loc['phase_profile']
        add(9,f"이 한 그룹의 {int(a.n)}개에서 ECAPA 오류는 {int(a.errors)}개({a.sae:.2f}%), 배열 위상 특성 오류는 {int(s.errors)}개({s.sae:.2f}%)였다. 등록 12명 균등 추측의 기대 오류율은 {a.uniform_chance_error:.2f}%이고 독립 그룹 CI는 없다.")
    t=available(10,'language_token_reliability.csv')
    if len(t):
        rows=t[t.model.eq('Qwen')&t.feature.eq('margin')]
        if len(rows):
            r=rows.iloc[0];add(10,f"로컬 Qwen의 첫 출력 위치에서 얻은 후보 간 실제 확률 margin은 공식 평가 {int(r.n)}개에서 오류 AUROC {r.auroc:.3f} [{r.auroc_low:.3f}, {r.auroc_high:.3f}]였다. 완전한 후보 확률이 있는 표본에 한정한다. Astra 서비스는 같은 확률을 제공하지 않았다.")
    t=available(11,'native_fusion_metrics.csv')
    if len(t):
        row=t[t.policy.eq('SV + native Qwen uniform')].iloc[0]
        add(11,f"Qwen의 실제 후보 확률을 균등 결합한 {int(row.n)}개에서 S/V 대비 {int(row.recovered)}개 복구, {int(row.introduced)}개 신규 오류였다.")
    t=available(11,'acoustic_control_contrasts.csv')
    if len(t):
        r=t[(t.group=='official')&(t.baseline=='ECAPA+WeSpeaker')&(t.policy=='ECAPA+WeSpeaker+Spatial')].iloc[0]
        add(11,f"같은 단일 마이크의 서로 다른 인코더 둘을 결합한 오류 {int(r.baseline_errors)}개에서 공간 모델을 추가하자 {int(r.recovered)}개 복구·{int(r.introduced)}개 신규 오류였다. 순개선 {r.net_pp:+.2f}%p [{r.low:.2f}, {r.high:.2f}], 회의 단위 정확 부호순열 p={r.paired_meeting_sign_p:.3f}, 일곱 비교 Holm p={r.holm_seven_contrasts:.3f}다. 비용 일치 비교는 아니다.")
    t=available(7,'two_acoustic_encoder_joint_errors.csv')
    if len(t):
        q=t[t.models.eq('ECAPA+Spatial+WeSpeaker')].set_index('population')
        add(7,f"동일 마이크에 WeSpeaker를 추가하여 세 모델 모두 틀린 발화는 A에서 {int(q.loc['A','joint_errors'])}개였다. 언어 정답은 그중 {int(q.loc['A','joint_errors']-q.loc['A','neither_language'])}개, 공식 B에서는 {int(q.loc['B','joint_errors'])}개 중 {int(q.loc['B','joint_errors']-q.loc['B','neither_language'])}개였다.")
    t=available(7,'joint_language_implementation_nulls.csv')
    if len(t):
        q=t[(t.protocol=='A')&(t.prior_misses=='Spatial and Acoustic')].set_index('language')
        w=t[(t.protocol=='A')&(t.prior_misses=='Spatial and both voice encoders')&(t.language=='any of the four')].iloc[0]
        add(7,f"같은 10턴에서 원 4B 구현은 13개 공동 실패 중 {int(q.loc['Qwen4B','correct'])}개, 별도 4B Q4는 {int(q.loc['Qwen4Q','correct'])}개를 맞혔다. 네 언어 구현의 적중 합집합은 {int(q.loc['any of the four','correct'])}개, 회의 내 네 예측을 함께 섞은 기대는 {q.loc['any of the four','expected']:.2f}개였다. WeSpeaker도 실패한 7개에서는 네 구현 모두 같은 한 발화만 맞혔다.")
    t=available(8,'array_panel_oracle.csv')
    if len(t):
        for r in t[t.dataset.eq('AMI full array')&t.scope.eq('pooled')&t.panel_complete].itertuples():
            add(8,f"실제 배열 순서가 확인된 AMI 두 회의의 공통 55개 표적 전부에서 {r.language_checkpoint} 언어 모델은 S/V 공동 실패 {int(r.sv_joint)}개 중 {int(r.language_correct_on_sv_joint)}개를 맞혔다. 고정 ID를 사용했고, 회의별 지표와 교집합을 array_panel_overlap.csv에 기록했다. 두 회의만으로 코퍼스 전체를 일반화하기 어렵다.")
    add(8,"언어 판정이 일부만 있는 회의에서는 고정 ID의 시간 가중 오류를 보고했다. 부분 표본에서 새로 최적화한 DER·전사 재배정 cpWER은 진단용 열에 따로 보존했다.")
    t=available(12,'summary.csv')
    if len(t):
        r=t[t.method.eq('asr')&t.model.eq('Acoustic')].iloc[0]
        add(12,f"ASR timestamp 기반 ECAPA의 DER은 {r.der_seconds_pct:.2f}% [{r.der_seconds_low:.2f}, {r.der_seconds_high:.2f}], Miss {r.miss_pct:.2f}%, 실제 ASR cpWER {r.asr_cpwer:.2f}%였다({int(r.n_meetings)}회).")
    t=available(12,'real_segmentation_routing.csv')
    if len(t):
        v=t[(t.method=='webrtc')&(t.policy=='duration')].iloc[0];a=t[(t.method=='asr')&(t.policy=='duration')].iloc[0]
        detail=f"개발에서 고정한 1초 길이 정책을 공식 평가 34회로 옮기면 ECAPA 대비 DER 순감소는 WebRTC {v.reduction_vs_acoustic_pp:+.2f}%p [{v.net_low:.2f}, {v.net_high:.2f}], ASR {a.reduction_vs_acoustic_pp:+.2f}%p [{a.net_low:.2f}, {a.net_high:.2f}]였다. WebRTC {int(v.segments):,}개 구간에서는 20 ms 프레임을 순서대로 처리해 라우팅을 재현했다."
        add(11,detail);add(12,detail)
    t=available(13,'physical_channel_quality.csv')
    if len(t):
        add(13,f"독립 좌석 sweep의 각도는 SRP 추정치이며 광학 위치 측정은 없다. 8회×16입력의 채널별 확인 구간에서 전부 0인 입력은 {t.all_zero.sum()}개였다. ECAPA의 기준 채널 1은 좌표 원점에서 {100*t[t.channel.eq(1)].radius_m.iloc[0]:.2f}cm인 고정 입력이다.")
    t=available(14,'causal_policy_metrics.csv')
    if len(t):
        p=t.set_index('policy');add(14,f"0.25초 파일럿 후 개발 회의에서 고정한 동일 gate에서, 추가 채널의 과거 구간을 저장하지 않은 재생 정책은 {int(p.loc['unbuffered','error'])}오류, 저장해 재처리하면 {int(p.loc['buffered','error'])}오류였다. 추가 채널 활성화는 소프트웨어로 모사했다.")
    t=available(14,'retained_core_contrasts.csv')
    if len(t):
        r=t[t.baseline.eq('retained4')&t.policy.eq('matched_buffer')].iloc[0]
        add(14,f"별도 통제에서 기존 4개 채널이 관측한 전체 구간과 동일한 394번의 요청을 유지하고, 새 채널과 관련한 초기 위상 정보만 바꿨다. 버퍼의 순개선은 {r.net_pp:+.2f}%p [{r.low:.2f}, {r.high:.2f}], 복구 {int(r.recovered)}개와 신규 오류 {int(r.introduced)}개였다.")
    t=available(14,'endpoint_metrics.csv')
    if len(t):
        p=t.set_index('policy')
        r=p.loc['margin'];v=p.loc['voice'];u=p.loc['uniform']
        add(14,f"원시 WAV 읽기부터 반환 ID까지 각 경로를 독립적으로 3회 측정했다. {int(r.meetings)}회 {int(r.n)}개에서 ECAPA는 평균 {v.wall_ms:.2f} ms({int(v.errors)}오류), 균등 S/V는 {u.wall_ms:.2f} ms({int(u.errors)}오류), 음성 margin으로 공간 처리를 요청한 정책은 {r.wall_ms:.2f} ms({int(r.errors)}오류, {int(r.spatial_calls)}회 추가 호출)였다. 발화 종료와 모델·등록의 사전 준비를 가정했다.")
        if (out(14)/'endpoint_benchmark_ready.json').exists():
            d=p.loc['duration']
            m=json.loads((out(14)/'endpoint_matched_random.json').read_text())
            chosen=json.loads((out(14)/'duration_matched_invocations.json').read_text())
            add(14,f"동일 회의 내 추가 공간 호출 횟수를 고정하고 위치를 10,000번 바꾸면 margin 정책의 관측 순복구 {m['observed_net']}개에 대응하는 기대는 {m['expected_random_net']:.2f}개였다(단측 p={m['p_one_sided']:.4f}). 길이 정책은 {int(d.errors)}오류, 평균 {d.wall_ms:.2f} ms로 음성 단독보다 {d.mean_saved_ms_vs_voice:.2f} ms [{d.saved_ms_low:.2f}, {d.saved_ms_high:.2f}]를 절약했다. 길이 정책과 같은 공간 호출 {chosen['spatial_only']}회의 무작위 배정은 평균 {chosen['random_mean_net']:.2f}개의 순복구, 추정 {chosen['random_mean_ms']:.2f} ms였다. 호출 수가 같아도 실제 처리 시간은 달랐다.")
    t=available(9,'ten_speaker_probe/metrics.csv')
    if len(t):
        sel=t[t.cohort.eq('strict different source turn')&t.kind.eq('whole')&((t.method!='phase')|t.k.eq(16))]
        counts=', '.join(f'{r.method} {int(r.errors)}/{int(r.n)}' for r in sel.itertuples())
        add(9,'별도 실물 사전 녹음으로 10명을 모두 등록하고, 등록과 같은 원 발언 또는 같은 원 음원이 겹치는 본 녹음 발언을 제외했다. '+counts+' 오류였다. 평가 발언을 한 사람은 3명, 원본 통화와 출력 위치 배치는 각각 하나다. 등록은 각 화자의 실제 1초 조각으로 고정했다.')
        r=t[(t.kind=='second')&(t.cohort=='strict different source turn')&(t.method=='ECAPA')]
        s=t[(t.kind=='second')&(t.cohort=='strict different source turn')&(t.method=='phase')&(t.k==2)]
        if len(r) and len(s):
            a=r.iloc[0];b=s.iloc[0]
            add(9,f"같은 엄격한 독립 원 발언에서 선택한 1초 창 {int(a.n)}개에서 ECAPA는 {int(a.errors)}오류, 2채널 위상 특성은 {int(b.errors)}오류였다. 창은 {int(a.turns)}개 원 발언에서 왔으며 독립 녹음은 하나다.")
    t=available(3,'astra_official_contrasts.csv')
    if len(t):
        r=t[(t.unit=='meeting')&(t.condition=='full')].iloc[0];s=t[(t.unit=='room')&(t.condition=='full')].iloc[0]
        add(3,f"Astra 282건(47회×6조건)은 입력 해시와 유효 ID가 전부 일치했다. 공식 평가 34개의 10턴 {int(r.baseline_errors)}오류에서 전체 과거(중앙 {r.median_prior_turns:g}턴)는 {int(r.errors)}오류로 줄었다. {int(r.recovered)}복구·{int(r.introduced)}신규, {r.gain:.2f}%p [{r.low:.2f}, {r.high:.2f}], 5개 문맥 Holm p={r.holm_five:.3f}, 9개 방 단위 Holm p={s.holm_five:.3f}.")
        add(3,"한 회의에서 일부 표적만 평가한 문맥 조건에는 전체 회의 DER을 기재하지 않았다. 고정 ID 시간 오류와 기존 전체 회의 순열을 적용한 시간 오류를 별도로 계산했다. 좁은 조건만으로 순열을 재학습한 값은 진단용 열에 보존했다.")
    t=available(11,'selective_astra/metrics.csv')
    if len(t):
        for r in t[(t.cohort=='official')&(t.gate=='disagree')].itertuples():
            add(11,f"실제 원시 S/V 화자 ID가 다를 때 두 후보로 좁힌 전체 과거 Astra를 {int(r.calls)}/{int(r.n)}회 호출했다. 균등 S/V {int(r.baseline_errors)}오류에서 {int(r.errors)}오류, {int(r.recovered)}복구·{int(r.introduced)}신규, 순개선 {r.gain:+.2f}%p [{r.low:.2f}, {r.high:.2f}]였다. 후보에 참 화자가 포함된 비율은 {100*r.reference_coverage:.2f}%다.")
    t=available(11,'selective_astra/thirteen_context_contrasts.csv')
    if len(t):
        j=t.set_index('cohort');s=j.loc['all S/V misses'];r=j.loc['also WeSpeaker miss'];b=j.loc['official also WeSpeaker miss']
        text=f"기존 10턴에서 S/V 공동 실패 13개 중 Astra는 {int(s.short_context_correct)}개를 맞혔다. 별도의 전체 과거·전체 후보 요청에서는 {int(s.full_correct)}개를 맞혔고, {int(s.gained)}개가 새 적중·{int(s.lost)}개가 새 오류였다(짝지은 정확검정 p={s.paired_exact_p:.3f}). WeSpeaker도 실패한 {int(r.n)}개에서는 {int(r.short_context_correct)}→{int(r.full_correct)}개, 공식 평가에서는 {int(b.short_context_correct)}→{int(b.full_correct)}개(분모 {int(b.n)})였다. 이 비교는 결과를 보고 선택한 13개에 한정한다."
        add(7,text);add(11,text)
    t=available(12,'language_complete_streams_4b_control.csv')
    if len(t):
        for r in t[t.model.eq('Qwen4Q')].itertuples():
            add(12,f"Qwen 4B Q4의 완결된 {r.meeting_id} 녹음에서 {r.segmentation}/{r.transcript} {int(r.segments)}구간은 DER {r.der:.2f}%와 cpWER {r.cpwer:.2f}%였다.")
    t=available(2,'astra_dose/metrics.csv')
    if len(t):
        for r in t[t.split.eq('eval_set')].itertuples():
            add(2,f"원 3개 등록 안에서 화자당 1개씩 2개 시드로 뽑고 같은 10턴을 고정한 {r.model}의 공식 평가 {int(r.targets)}개에서 1→3개 SAE는 {r.baseline_sae:.2f}→{r.three_sae:.2f}%, 순개선 {r.gain_pp:+.2f}%p [{r.low:.2f}, {r.high:.2f}]였다. 세 모달리티에 정확히 같은 등록 ID를 썼다.")

    t=available(2,'astra_dose/local_metrics.csv')
    if len(t):
        for r in t[t.split.eq('eval_set')].itertuples():
            add(2,f"동일 Astra 등록 payload를 사용한 로컬 Qwen {r.checkpoint}에서 완성된 공식 {int(r.n)}개 표적의 등록 1→3개 SAE는 {r.one_sae:.2f}→{r.three_sae:.2f}%, 순개선 {r.gain:+.2f}%p [{r.low:.2f}, {r.high:.2f}]였다. 동일한 체크포인트, 2개 스레드, 매 호출 프롬프트 캐시 해제로 두 등록량을 새로 실행했다.")

    t=available(2,'external/high_dose_4b_metrics.csv')
    if len(t):
        k=t[t.dataset.eq('pooled')&t.model.eq('Qwen4Q')&t.coverage_panel.eq('including all prior')].set_index('dose')
        k.index=k.index.astype(str)
        if len(k):add(2,f"AMI·ICSI의 사전 표집 {int(k.iloc[0].targets)}개 표적에 같은 2개 시드와 여섯 등록량을 모두 실행했다. 1개·3개·10개·과거 전체 등록의 Qwen 4B Q4 오류율은 "+', '.join(f"{k.loc[n,'sae']:.2f}%" for n in ['1','3','10','all'])+"였다. 같은 참조 ID로 실행한 ECAPA를 별도 열에 제공한다. 전체 참조의 문맥 초과도 오류에 포함한다.")

    t=available(9,'ten_speaker_probe/target_wer_summary.csv')
    if len(t):
        r=t[t.panel.eq('strict different source turn')].iloc[0]
        add(9,f"이 실물 녹음의 엄격한 {int(r.n)}개 독립 원 발언에서 대상 ASR WER은 {r.wer:.2f}%({int(r.edits)}/{int(r.reference_words)}단어)였다. 사전 10명 등록의 1초당 전사는 합쳐서 {int(r.enrollment_words)}단어였다. 각 등록 1초의 정확한 원 전사는 없다.")
    t=available(9,'ten_speaker_probe/oracle_target_contrasts.csv')
    if len(t):
        for r in t[t.panel.eq('strict different source turn')].itertuples():
            add(9,f"1초 등록과 대화 이력을 같은 ASR로 유지하고 대상의 전체 발언만 원 전사로 바꾸면, Qwen {r.model}의 엄격한 {int(r.n)}개 오류는 {int(r.asr_errors)}→{int(r.oracle_target_errors)}개였다. 단일 녹음·같은 3명의 반복 발언이다.")

    t=available(14,'equal_budget_fixed_mixtures.csv')
    if len(t):
        b=t[t.comparison.eq('equal wall time')].set_index('policy')
        a=t[t.comparison.eq('equal SAE')].set_index('policy')
        d=b.loc['duration'];m=b.loc['margin'];speed=a.loc['duration']
        add(14,f"공간 단독·음성 단독·균등 S/V를 발화와 무관하게 무작위로 배정하는 정책 중 평가 자료에서 가장 유리한 조합을 계산했다. 평균 {d.measured_limit:.2f} ms에서 길이 규칙의 SAE는 {d.measured_other:.2f}%, 고정 처리 조합의 기대 SAE는 {d.best_fixed_mix_other:.2f}%로 차이는 {d.routing_gain:+.2f}%p [{d.low:.2f}, {d.high:.2f}]였다. 동일한 방법에서 margin 규칙 차이는 {m.routing_gain:+.2f}%p [{m.low:.2f}, {m.high:.2f}]였다. 같은 SAE를 허용하면 길이 규칙은 {speed.routing_gain:.2f} ms 빨랐지만 회의 bootstrap 중 고정 조합이 해당 SAE에 도달한 것은 {int(speed.bootstrap_feasible)}/10,000회다. 고정 혼합값은 실측 단일 경로를 이용한 사후 기대값이다.")

    t=available(2,'external/high_dose_4b_metrics.csv')
    if len(t):
        k=t[t.dataset.eq('pooled')&t.model.eq('Qwen4Q')&t.coverage_panel.eq('counts through 10')].set_index('dose')
        k.index=k.index.astype(str)
        if len(k):
            add(2,f"1·2·3·5·10개 등록량을 모두 채운 별도 외부 공통 표적은 {int(k.iloc[0].targets)}개({int(k.iloc[0].meetings)}회, 두 시드)였다. Qwen 4B Q4의 1개와 10개 SAE는 {k.loc['1','sae']:.2f}%, {k.loc['10','sae']:.2f}%였다. 전체 과거까지 끝난 표본과 분모가 다르다.")

    t=available(12,'real_segmentation_routing.csv')
    if len(t):
        for r in t[t.method.eq('diarizen')&t.policy.isin(['uniform_sv','acoustic_margin'])].itertuples():
            name='균등 S/V' if r.policy=='uniform_sv' else 'ECAPA margin이 작을 때만 공간 점수를 더한 정책'
            message=f"DiariZen 구간을 고정한 공식 {int(r.meetings)}회 {int(r.segments)}구간의 {name}은 ECAPA 대비 DER {r.reduction_vs_acoustic_pp:+.2f}%p [{r.net_low:.2f}, {r.net_high:.2f}] 순감소였다. 고정 화자 ID에서 복구된 활동은 {r.fixed_recovered_s:.2f}초, 새 오류는 {r.fixed_introduced_s:.2f}초, 논리적 공간 호출은 {int(r.spatial_calls)}회다. 실제 음성 점수는 구간 끝에서만 얻었고 이 표의 비용은 실측 지연이 아니다."
            add(12,message);add(11,message)

    t=available(8,'array_language_size_contrast.csv')
    if len(t):
        r=t[t.condition.eq('both S/V wrong')].iloc[0]
        add(8,f"AMI 배열 55개 중 두 Qwen 체크포인트의 예측 ID는 {int(t.iloc[0].identical_language_labels)}개에서 같았다. S/V 공동 실패 {int(r.targets)}개 중 4B만 {int(r.only_small)}개, 30B만 {int(r.only_large)}개, 둘 다 {int(r.both_correct)}개를 맞혔다.")

    t=available(12,'native_vs_single_output.csv')
    if len(t):
        r=t.set_index('system');a=r.loc['native multi-speaker diarization'];b=r.loc['one registered speaker per detected interval']
        add(12,f"같은 {int(a.meetings)}회·UEM에서 다중 동시 화자 출력을 보존한 원 DiariZen DER은 {a.der:.2f}% [{a.low:.2f}, {a.high:.2f}], 검출 활동 구간당 등록 화자 한 명을 선택한 margin 정책은 {b.der:.2f}% [{b.low:.2f}, {b.high:.2f}]였다. Miss는 각각 {a.miss_pct:.2f}%·{b.miss_pct:.2f}%였다. 출력이 표현할 수 있는 중첩 화자 수가 다르다.")
