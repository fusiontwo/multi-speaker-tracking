"""Guide-level disposition of old evidence, new experiments and external inputs.

Counts of executed jobs are never substituted for scientific validation or
physical measurements. Historical failed evidence remains accessible.
"""
import argparse
import csv
import fcntl
import html
import json
from pathlib import Path
import time
from .common import dump,sha


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def writecsv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def analysis_overview(root,prior):
    path=prior/'report/result_highlights.csv'
    if not path.exists():return ''
    with path.open() as f:rows=list(csv.DictReader(f))
    def value(experiment,condition,metric):
        row=next((r for r in rows if (r['experiment'],r['condition'],r['metric'])==(experiment,condition,metric)),None)
        return f"{float(row['value']):.2f}%" if row else '미집계'
    body=['<h2>현재까지 확인된 주요 분석</h2>',
        '<p>아래 수치는 완료된 복구 실험의 집계에서 읽습니다. 조건별 평균과 전체 단어 수 가중 점수를 구분하며, 통계적 비교의 단위와 신뢰구간은 연결된 원표를 따릅니다.</p>',
        '<ul><li><strong>LibriCSS의 공간 처리:</strong> test 공식 WER는 raw mono '+value('LibriCSS test','raw_mono','WER (%)')+
        ', single-channel CSS '+value('LibriCSS test','css_mono','WER (%)')+', multichannel CSS/MVDR '+value('LibriCSS test','css_mc_mvdr','WER (%)')+
        '입니다. 동일한 644개 공식 test 구간의 전체 오류 수/정답 단어 수로 집계했습니다.</li>',
        '<li><strong>NOTSOFAR 화자 분리:</strong> 화자 수 미제공 조건에서 ECAPA/AHC의 장치별 평균 DER는 '+value('NOTSOFAR test','ECAPA/AHC','der (%)')+
        ', Community-1은 '+value('NOTSOFAR test','Community-1','der (%)')+'입니다. test 386개 장치 녹음을 사용하며 회의 내 여러 장치의 상관관계를 통계에서 고려합니다.</li>',
        '<li><strong>화자 수 한도:</strong> 4개 슬롯 SortFormer의 평균 DER는 N≤4에서 '+value('NOTSOFAR test','SortFormer N<=4','der (%)')+
        ', N&gt;4에서 '+value('NOTSOFAR test','SortFormer N>4','der (%)')+'입니다. 서로 다른 녹음 집단의 기술 통계이며 화자 수만의 인과 효과는 아닙니다.</li>',
        '<li><strong>통합 효과:</strong> 동일한 48개 개발 구간의 평균 cpWER는 A '+value('D A/S/L','A','cpWER (%)')+
        ', A+S '+value('D A/S/L','A+S','cpWER (%)')+', A+S+L '+value('D A/S/L','A+S+L','cpWER (%)')+
        '입니다. 이 구현에서는 언어 처리 추가가 공간 처리 이후의 점수를 더 개선하지 않았습니다. 모델 용량·연산량 차이가 포함된 파일럿입니다.</li>',
        '<li><strong>대상 화자 추출의 진폭 정정:</strong> 추출 모델마다 보정되지 않은 출력 진폭이 달랐습니다. 기존 원 출력의 ASR 및 절대 에너지 판정은 이 영향을 포함하므로 모델 성능 결론으로 사용을 보류합니다. 저장된 같은 파형에 동일한 진폭 처리 기준을 적용한 재평가에서 평균 대상 WER는 SpeakerBeam 42.71%, 분리 후 등록음 선택 36.85%였습니다. SI-SDRi는 배율에 불변인 지표입니다.</li></ul>',
        '<p><a href="../../recovery_20261116/report/result_highlights.csv">위 수치의 원표</a> · <a href="../../recovery_20261116/report/paired_experiment_statistics.csv">paired 통계</a> · <a href="../../recovery_20261116/report/paired_condition_ci.csv">C1/C3/D 조건별 신뢰구간</a></p>',
        '<h3>ALM 결과 해석과 정정</h3><p>일부 ALM 응답은 요구한 화자별 전사 대신 메타데이터를 생성했습니다. 본 C3 점수는 이 출력 형식 실패까지 포함한 파이프라인 결과이며, 모델의 음성 인식 능력 자체로 일반화할 수 없습니다. 원 응답과 WER/cpWER는 보존합니다.</p>']
    audit=root/'review/audio_schema_correction.csv'
    if audit.exists():
        with audit.open() as f:records=list(csv.DictReader(f))
        changed=sum(r['original_valid_schema']!=r['corrected_valid_schema'] for r in records)
        body.append(f'<p>전사 목록이 없는 응답을 유효한 형식으로 집계하던 오류를 별도 표에서 정정했습니다: {changed}/{len(records)}건의 형식 판정 변경. <a href="../review/audio_schema_correction.csv">정정표와 원 응답 경로</a>. 일반 전사/간단한 JSON의 추가 비교는 사후 탐색 실험으로 분리합니다.</p>')
    body.append('<h3>추가 실험의 해석 범위</h3><p>WOLF는 별도 사람 주석이 없어 헤드셋 자동 전사 기준 잠정 결과입니다. 이동·교차 추적과 거리·방 변화 합성은 생성 좌표 기준이며, 현재 UMA-16 배치의 실측 각도 오차를 대신하지 않습니다. 모델 실행 완료와 독립적인 정답 자료에 의한 성능 검증을 구분합니다.</p>')
    return '\n'.join(body)


def run(args):
    root=Path(args.run).resolve();prior=Path(args.prior).resolve();out=root/'report';out.mkdir(parents=True,exist_ok=True)
    report_lock=(out/'completion_report.lock').open('w');fcntl.flock(report_lock,fcntl.LOCK_EX)
    old=read(prior/'report/coverage.json',{})
    requirements=[dict(r,source_run=str(prior),required=r['status']!='future_work') for r in old.get('requirements',[])]
    byid={r['id']:r for r in requirements}
    state=read(root/'state.json',{})
    constraint=read(root/'scope_constraints.json',{})
    offline=read(root.parent/'offline_completion_20261116/completion.json',{})
    if offline:constraint.update(new_audio_playback_authorized=False,new_audio_capture_authorized=False,
        current_scope='Existing-file computation and report updates only; physical stop remains in force',
        latest_request='UMA-16에서 직접 소리낼 필요없는 작업들만 일단 싹 수행해.')
    def stateof(job):return state.get(job,{}).get('status','pending')
    def add(id,description,status,evidence,remaining='',**extra):
        r=dict(id=id,description=description,status=status,evidence=evidence,remaining=remaining,required=True,source_run=str(root),**extra)
        if id in byid:byid[id].update(r)
        else:requirements.append(r);byid[id]=r
    tracking=read(root/'tracking/completion.json',{})
    if tracking.get('completed')==585:
        for ident,description in [('B3-P','Separation -> embedding -> clustering, static/moving/crossing'),('B3-Q','DoA tracks -> steered audio -> embedding -> global ID, Q7/Q16')]:
            add(ident,description,'completed_synthetic',585,'Known generated trajectories in nominal-array simulation. Physical trajectories remain a separate unmet B1 requirement.')
        add('Fig3-angle-similarity','Five angular spacings x five voice-similarity quintiles, paired P/Q/raw','completed_synthetic',str(root/'tracking/fig3_synthetic_angle_similarity.png'),'The figure explicitly describes synthetic geometry, not a surveyed UMA-16 recording.')
    else:
        for ident in ['B3-P','B3-Q']:byid[ident].update(status=stateof('06_multisource_tracking'),new_experiment='tracking/protocol.json')
        add('Fig3-angle-similarity','Angle x voice-similarity comparison',stateof('06_multisource_tracking'),str(root/'tracking'))
    wolfin=read(root/'wolf_input/completion.json',{})
    verified=read(root/'wolf_input/verified_reference_receipt.json',{}).get('all_selected_windows_verified') is True
    for ident,job,folder,description in [
        ('C1-WOLF','03_wolf_text','wolf_text','WOLF text correction and controlled-error conditions'),
        ('C3-WOLF','04_wolf_audio','wolf_audio','WOLF T0-T4 and misleading/oracle-candidate conditions')]:
        execution=stateof(job)
        add(ident,description,execution if execution!='completed' or verified else 'completed_exploratory_unverified_reference' if constraint.get('wolf_human_annotations_available') is False else 'awaiting_reference_review',str(root/folder),
            'User confirmed no separate human annotations. Current references are independent headset-ASR candidates with possible crosstalk. Completed model execution and provisional scores cannot validate WOLF accuracy.',
            execution_status=execution,reference_verified=verified)
    add('A2-slices','Active-speaker count, duration, overlap, reference word imbalance and session slices',stateof('08_guide_slices'),str(root/'guide_slices'))
    amplitude=read(root/'tse_amplitude_correction/completion.json',{})
    add('A3-amplitude-correction','Scale-consistent A3 ASR and absent-output sensitivity from preserved waveforms',
        'completed' if amplitude.get('conditions')==800 else stateof('08a_tse_amplitude_correction'),str(root/'tse_amplitude_correction'),
        'Raw model output gains differ strongly. Original scale-sensitive WER/energy conclusions are withheld; same peak normalization for ASR, mixture-projection energy sensitivity without target reference.')
    diagnostic=read(root/'audio_format_diagnostic/completion.json',{})
    add('C3-format-diagnostic','Output-format sensitivity on 41 paired existing development mixtures',
        'completed' if diagnostic.get('completed')==82 else stateof('08b2_audio_format_diagnostic'),str(root/'audio_format_diagnostic'),
        'Post-hoc exploratory plain-transcript versus single-text JSON diagnostic. Primary C3 responses and scores are unchanged. Format failure does not establish inability to recognize speech.')
    gate=read(root/'empirical_output_gate/result.json',{})
    gate_pass=gate.get('all_ten_outputs_verified') is True
    add('Tier3-empirical-gate','Fresh directly recorded-template positive/negative controls',
        ('passed' if gate_pass else 'failed_validation') if gate else stateof('07_empirical_output_gate'),gate or str(root/'empirical_output_gate'),
        'Every output must pass detection, timing and PCM checks. Passing probes is not a speech trial or geometric survey.')
    if gate_pass:
        for ident in ['Tier3-gate','Tier3-gate-recheck']:
            byid[ident]['required']=False;byid[ident]['status']='historical_failed_validation'
            byid[ident]['remaining']+=' Fresh independent probe capture passed; original failures remain preserved.'
    speech=read(root/'physical_speech/completion.json',{})
    add('Tier3-physical-speech','Actual synchronized known-source multi-speaker speech recording',
        'completed' if speech.get('validated') is True else speech.get('status','awaiting_passing_gate' if not gate_pass else stateof('07a2_physical_speech_capture')),
        speech or 'No validated physical speech result yet','Known source identities, per-trial codes, automatic isolated-source VAD and estimated arrival timing. Digital SIR is not asserted as received acoustic SIR; no manual transcript or coordinate truth.')
    features=read(root/'fixed_layout_features/completion.json',{})
    add('B1-fixed-layout-features','Measured channel levels, GCC/TDOA and held-out IPD consistency in unchanged layout',
        'completed' if features.get('devices')==10 else stateof('07a_fixed_layout_features'),features or str(root/'fixed_layout_features'),
        'Actual PCM channel relations only. Absolute SPL, physical channel labels and measured angular errors are not inferred.')
    physical=list((root/'physical_measurements').glob('*/result.json'))
    add('B1-geometry','Independent source survey, verified PCM mapping and measured DoA error',
        'unavailable_metric_survey',len(physical),
        'User supplied an approximate schematic without metric coordinates or USB correspondence. Nominal geometry and schematic pixels are not source-coordinate truth.')
    add('B1-moving-distance-room','Physical 0.3/1/2m, room changes, static/moving angle sweeps',
        'not_executed_user_fixed_layout' if constraint.get('keep_existing_layout') else 'awaiting_physical_measurements',str(root/'physical_inputs/capture_plan.json'),
        'User prefers the existing layout unchanged. Original physical interventions are not executed. Public measured RealMAN and explicitly simulated geometry provide supplementary evidence only.')
    geometry=read(root/'geometry_simulation/completion.json',{})
    add('B1-fixed-layout-simulation','Supplementary 0.3/1/2m, ten angles, two simulated rooms, static/moving sensitivity',
        'completed_synthetic' if geometry.get('completed')==600 else stateof('07b_geometry_simulation'),str(root/'geometry_simulation'),
        '600 generated conditions, plane-wave versus spherical-wave steering. Does not satisfy the original physical-intervention requirement.')
    add('Fig2-measured-DoA','Physical UMA-16 measured DoA confusion matrix','awaiting_physical_measurements',None,
        'No measured-angle figure can be produced before independent source positions and valid captures exist.')
    add('C3-audibility-review','Optional independent listening audit of counterfactual responses','not_performed',
        str(root/'review/audibility_review.csv'),'The guide counterfactual controls use complete known-source transcripts and isolated-source ASR. Lexical support and recognizability remain proxies for audibility; no human listening adjudication is claimed.')
    byid['C3-audibility-review']['required']=False
    byid['Figures']['remaining']='Fig. 2 requires independent physical positions; Fig. 3 has a separately labeled synthetic experiment once B3 completes.'
    byid['Figures']['status']='partial'
    extension=root.parent/'extension_20261116';extended=read(extension/'report/completion.json',{})
    if extended:
        constraint.update(latest_request=read(extension/'protocol.json')['user_request'],current_scope='Expanded software experiments and analysis; no new playback, capture, mixer access, or physical interventions')
        for ident,description,evidence,remaining in [
            ('A1-clean','ECAPA clean identity, original dev and disjoint test speaker grids',str(extension/'clean_test_identity/summary.json'),'23,125 test trials; enrollment/query utterances disjoint. N remains enrollment inventory.'),
            ('A3','SpeakerBeam and blind extraction, independent clean test speaker grid',str(extension/'target_extraction_test/trials.jsonl'),'400 test cases, 2 methods; matched ASR amplitude. Public 8-kHz model; K=3 stress test.'),
            ('B2-channel-controls','Analytical controls plus shared-neural 2/4/8/16 real input channels',str(extension/'neural_channels/completion.json'),'200 paired mixtures x 11 methods. Same mono encoder per microphone plus mask consensus and MVDR; not a pretrained 16-channel spatial encoder.'),
            ('C1','Original context and confidence grid on all 129 test meetings',str(extension/'text_test/summary.json'),'1,806 conditions; up to 12 fixed target utterances per meeting. Released test baseline was previously seen; no new test tuning.'),
            ('C2-injection','Controlled test errors and no-error controls',str(extension/'text_test/C2'),'140 conditions, first five test meetings. Suggestions are not verified content recovery.'),
            ('C2-real-recovery','Actual acoustic errors on 516 test windows, four contexts',str(extension/'real_errors_test/completion.json'),'2,064 conditions. Reference-alignment proxies, not human listening adjudication.'),
            ('C3','All seven original audio-language conditions on 516 test windows',str(extension/'audio_test/completion.json'),'3,612 conditions. Fixed original prompt; format failure scored separately. GPU energy excludes CPU.'),
            ('C3-heldout-format','Unchanged development prompt-format diagnostic on 129 test meetings',str(extension/'audio_format_diagnostic/completion.json'),'258 additional responses, first frozen window per meeting. Lexical-content sensitivity, not a replacement speaker-attributed score.'),
            ('D-eight','All eight original pipelines on 516 test windows',str(extension/'fusion_test/summary.json'),'4,128 conditions. Different pipelines are not a pure causal modality experiment.'),
            ('D-common-backbone','One jointly trained model, eight feature masks, 516 test windows',str(extension/'common_backbone/completion.json'),'8,256 conditions including known-count oracle. One frozen checkpoint/threshold, fixed transcript/times. Attribution task only.'),
            ('Calibration-heldout','Development-frozen identity and target-presence thresholds',str(extension/'heldout_calibration/completion.json'),'50 identity rules and 2 target-presence methods; dev/test LibriSpeech identities disjoint.'),
            ('Calibration-speaker-confidence','Development-only probability calibration and correction acceptance',str(extension/'speaker_confidence/completion.json'),'24 dev train / 12 dev calibration / 129 test meetings; post-inference gating, no decoding-cost saving.')]:
            add(ident,description,'completed',evidence,remaining)
            byid[ident]['source_run']=str(extension)
        byid['Statistics']['remaining']='Meeting/source-pairing bootstrap; original pilot precision planning retained. Small synthetic pairing count limits population generalization; nominal planning is not achieved power.'
    full=all(not r.get('required',True) or r['status'] in ['completed','completed_synthetic','passed'] for r in requirements)
    tables={};text=[]
    baseline={}
    for p in (root/'wolf_acoustic').glob('*/result.json'):
        r=read(p);baseline[r['session']]=r['metrics']['unknown']
    for p in (root/'wolf_text/C1_metrics').glob('*/*.json'):
        r=read(p);base=baseline.get(r['session'],{})
        text.append(dict(session=r['session'],context=r['context'],confidence=r['confidence'],
            wder_before=r['wder_before'],wder_after=r['wder_after'],damage_rate=r['damage_rate'],
            cpwer_before=base.get('cpwer',{}).get('error_rate'),cpwer_after=r['cpwer']['error_rate'],
            abstentions=r['abstentions'],reference_status='UNVERIFIED headset ASR; not human ground truth'))
    tables['wolf_text_provisional']=text
    audio=[]
    for p in (root/'wolf_audio').glob('*/*.json'):
        r=read(p)
        if 'condition' not in r or 'metrics' not in r:continue
        m=r['metrics'];audio.append(dict(case=r['case']['id'],condition=r['condition'],
            cpwer=m['cpwer']['error_rate'],wer=m['wer'],overlapped_word_recall=m.get('overlapped_word_recall'),
            reference_status='UNVERIFIED headset ASR; not human ground truth'))
    tables['wolf_audio_provisional']=audio
    for name,rows in tables.items():writecsv(out/(name+'.csv'),rows)
    writecsv(out/'requirements.csv',requirements)
    dump(out/'requirements.json',dict(all_research_requirements_complete=full,requirements=requirements,
        scope_constraints=constraint,current_file_only_work=offline,software_extension=extended,
        guide_sha256=sha(Path(__file__).resolve().parents[1]/'multispeaker_research_design_and_spatial_features.md') if (Path(__file__).resolve().parents[1]/'multispeaker_research_design_and_spatial_features.md').exists() else sha(prior.parents[1]/'multispeaker_research_design_and_spatial_features.md'),
        updated=time.time(),execution_does_not_imply_validation=True))
    checks=[]
    def check(name,actual,expected):checks.append(dict(name=name,actual=actual,expected=expected,passed=actual==expected))
    check('WOLF prepared recordings',wolfin.get('recordings',0),14)
    check('WOLF acoustic outputs',len(list((root/'wolf_acoustic').glob('*/result.json'))),14)
    check('WOLF C1 conditions',len(text),196)
    check('WOLF controlled C2',len(list((root/'wolf_text/C2').glob('*.json'))),140)
    wp=read(root/'wolf_audio/protocol.json',{})
    check('WOLF C3 paired responses',len(audio),wp.get('n_cases',56)*7)
    check('ALM fixed format diagnostic responses',diagnostic.get('completed',0),82)
    check('A3 amplitude-corrected conditions',amplitude.get('conditions',0),800)
    check('B3 declared cases',len(list((root/'tracking').glob('*/result.json'))),585)
    check('B3 condition results',sum(len(read(p)['conditions']) for p in (root/'tracking').glob('*/result.json')),585*9)
    for folder,methods in [('tracking',{'raw_known','raw_unknown','P_known','P_unknown','Q7_known','Q7_unknown','Q16_known','Q16_unknown','Q16_tracks'}),
                           ('geometry_simulation',{'plane_wave_framewise','plane_wave_causal','spherical_wave_framewise','spherical_wave_causal'})]:
        protocol=read(root/folder/'protocol.json',{})
        planned={c['id'] for c in protocol.get('cases',[])}
        results=[read(p) for p in (root/folder).glob('*/result.json')]
        actual={r['case']['id'] for r in results}
        check(folder+' exact case IDs',bool(planned) and actual==planned,True)
        check(folder+' exact method sets',bool(results) and all(set(r['conditions'])==methods for r in results),True)
    check('Simulated geometry cases',geometry.get('completed',0),600)
    check('Simulated geometry conditions',sum(len(read(p)['conditions']) for p in (root/'geometry_simulation').glob('*/result.json')),600*4)
    slices=read(root/'guide_slices/completion.json',{})
    check('A2 saved-prediction slices',slices.get('recording_conditions',0),2575)
    dump(out/'execution_audit.json',dict(checks=checks,all_declared_new_software_grids_complete=all(c['passed'] for c in checks),
        all_research_requirements_complete=full,note='Grid counts do not establish human-reference validity, actual physical motion, or independent source geometry.'))
    runner=read(root/'runner.json',{})
    dump(out/'completion_disposition.json',dict(all_original_guide_requirements_satisfied=full,
        current_file_only_work=offline,
        runner_status=runner.get('status'),executed_stages=sum(s.get('status')=='completed' for s in state.values()),
        failed_stages=[j for j,s in state.items() if s.get('status')=='failed'],
        blocked_stages=[j for j,s in state.items() if s.get('status')=='blocked'],
        all_declared_new_software_grids_complete=all(c['passed'] for c in checks),scope_constraints=constraint,
        unmet_requirements=[dict(id=r['id'],status=r['status'],remaining=r['remaining']) for r in requirements if r.get('required',True) and r['status'] not in ['completed','completed_synthetic','passed']]))
    body=['<!doctype html><meta charset="utf-8"><title>연구 가이드 전체 요구 사항 추적</title>',
        '<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:20px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left;vertical-align:top}img{max-width:100%}</style>',
        '<h1>연구 가이드 전체 요구 사항 추적</h1>',
        '<p><strong>상세 연구 보고서:</strong> <a href="research_report.html">본문·그래프 HTML</a> · <a href="research_report.pdf">인쇄·공유용 PDF</a></p>',
        ('<p><strong>확대 소프트웨어 실험 완료:</strong> 129개 평가 회의, 독립 clean 화자, 신경망 채널 비교, 공통 모델, 고정 보정 기준. <a href="research_report.html#extension">상세 보고서 14절</a> · <a href="../../extension_20261116/report/execution_audit.json">추가 범위 실행 점검</a> · <a href="../../extension_20261116/state.json">추가 실행 상태</a></p>' if extended else ''),
        '<p><strong>전체 완료: '+('예' if full else '아니요')+'</strong>. 자동 실행 완료와 실험 검증 완료를 별도로 기록합니다. 현장 실측이나 사람의 검토가 없는 항목을 자동 완료 처리하지 않습니다.</p>',
        '<p>사용자 조건: 기존 장비 배치를 유지합니다. 새 재생·녹음은 중단된 상태이며, 기존 파일만을 이용한 계산과 보고서 작업을 수행합니다. 거리·이동·방 변경은 실제 조작하지 않으며, 공개 실측 데이터와 명시적인 합성 실험을 보완 자료로 제공합니다.</p>',
        ('<p><strong>기존 파일만으로 수행 가능한 추가 작업: 완료.</strong> <a href="../../offline_completion_20261116/index.html">추가 분석·그래프·원표·현재 완료 범위</a>. 중단 전 완료한 마지막 잡음 코드 검사는 2/10 통과였고, 전체 10출력 검증은 미충족입니다. WOLF 사람 주석은 미검증 상태로 유지합니다.</p>' if offline else ''),
        '<p><a href="../../recovery_20261116/report/index.html">기존 35단계 결과</a> · <a href="requirements.json">요구 사항 원본</a> · <a href="execution_audit.json">새 실행 결과 수 점검</a> · <a href="../state.json">새 실행 상태</a></p>',
        analysis_overview(root,prior),
        '<h2>요구 사항별 상태</h2><table><tr><th>ID</th><th>요구 사항</th><th>상태</th><th>남은 조건·해석 범위</th></tr>']
    for r in requirements:body.append('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ['id','description','status','remaining'])+'</tr>')
    body.append('</table><h2>추가 결과와 현장 입력</h2><ul>')
    links=[('WOLF 텍스트 교정: 미검증 전사 기준 잠정 지표','wolf_text_provisional.csv'),('WOLF ALM: 미검증 전사 기준 잠정 지표','wolf_audio_provisional.csv'),
        ('WOLF 전사 검토 양식','../wolf_input/human_review.csv'),('B3 P/Q 전체 지표','../tracking/metrics.csv'),('B3 paired CI','../tracking/paired_ci.json'),
        ('A2 발화 길이·활성 화자 수별 지표','../guide_slices/time_slices.csv'),('A2 발화량 불균형·overlap·세션별 지표','../guide_slices/recording_slices.csv'),
        ('새 동시 출력 검증 결과','../empirical_output_gate/result.json'),('현장 장치·좌표 입력 양식','../physical_inputs/setup_template.json'),('현재 배치 유지 측정 계획','../physical_inputs/current_layout_plan.json'),
        ('사용자 배치 유지 조건','../scope_constraints.json'),('거리·방·이동 합성 보완 실험','../geometry_simulation/metrics.csv'),
        ('ALM 출력 형식 판정 정정 — 원 응답 보존','../review/audio_schema_correction.csv'),('독립 청취 검토 양식','../review/audibility_review.csv'),
        ('추가 실험 평균 지표','../supplementary_statistics/means.csv'),('추가 실험 paired 신뢰구간','../supplementary_statistics/paired_contrasts.json'),
        ('현재 배치 실제 음성 녹음 상태','../physical_speech/completion.json'),('현재 배치 채널 관계 실측','../fixed_layout_features/completion.json')]
    links.append(('ALM 출력 형식 탐색 비교 — 본 점수와 별도','../audio_format_diagnostic/summary.json'))
    for label,href in links:
        if (out/href).exists():body.append('<li><a href="'+href+'">'+html.escape(label)+'</a></li>')
    body.append('</ul>')
    if (root/'tracking/fig3_synthetic_angle_similarity.png').exists():body.append('<h2>합성 공간 조건의 각도 × 음색 유사도</h2><p>실제 UMA-16의 실측 각도 그림이 아닙니다.</p><img src="../tracking/fig3_synthetic_angle_similarity.png">')
    if (root/'fixed_layout_features/measured_channel_relations.png').exists():body.append('<h2>현재 배치에서 측정한 채널 관계</h2><p>실제 PCM 레벨·시간차·위상 반복성입니다. 도식 번호, 실측 각도, 절대 음압을 뜻하지 않습니다.</p><img src="../fixed_layout_features/measured_channel_relations.png">')
    if (root/'geometry_simulation/simulation_direction_confusion.png').exists():body.append('<h2>거리별 방향 추정 합성 보완 실험</h2><p>기존 배치를 이동하지 않았습니다. 아래 결과는 생성한 좌표와 간소화한 반사 모델에만 해당합니다.</p><img src="../geometry_simulation/simulation_direction_confusion.png">')
    (out/'index.html').write_text('\n'.join(body))
    from .research_report import build as detailed_report
    detailed_report(root,prior)
    print(json.dumps(dict(guide_complete=full,new_software_audit=all(c['passed'] for c in checks),tables={k:len(v) for k,v in tables.items()})),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);run(p.parse_args())
