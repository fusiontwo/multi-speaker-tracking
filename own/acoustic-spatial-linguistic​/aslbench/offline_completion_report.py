"""Reconcile completed computation with the user's prohibition on new playback."""
import argparse
import csv
import html
import json
import shutil
from datetime import datetime
from pathlib import Path
from .common import dump,sha


def read(path):return json.loads(path.read_text())


def run(args):
    out=Path(args.output).resolve();prior=Path(args.prior).resolve();root=Path(args.run).resolve()
    stats=read(out/'statistics/completion.json');features=read(out/'saved_recording_features/completion.json')
    review=read(out/'wolf_reference_review/completion.json');ref=read(out/'wolf_reference_status/validation.json')
    checks=[]
    def check(name,actual,expected):checks.append(dict(name=name,actual=actual,expected=expected,passed=actual==expected))
    check('Prior computational grid audit',read(prior/'integrity_audit.json')['automated_grid_integrity_passed'],True)
    check('Supplementary computational grid audit',read(root/'report/execution_audit.json')['all_declared_new_software_grids_complete'],True)
    check('Corrected A3 cases',stats['A3_trials'],400)
    check('A3 subgroup rows',stats['A3_condition_rows'],24)
    check('A3 paired subgroup comparisons',stats['A3_paired_subgroups'],12)
    check('Unknown speaker conditions',stats['A1_unknown_conditions'],50)
    check('Supplementary scientific figures',stats['figures'],4)
    check('Saved recording feature files',len(list((out/'saved_recording_features').glob('*/spatial_features.npz'))),10)
    check('Saved recording feature summaries',features['devices'],10)
    check('WOLF candidate review rows',review['candidates'],4164)
    check('WOLF full headset intervals',review['headset_intervals'],156)
    check('WOLF incomplete reference rejected',ref['complete'],False)
    check('No reviewed reference fabricated',(out/'wolf_reference_status/manifest_reviewed.json').exists(),False)
    check('New annotation contract tests',read(out/'test_receipt.json')['passed'],True)
    passed=all(c['passed'] for c in checks)
    dump(out/'execution_audit.json',dict(all_passed=passed,checks=checks,
        note='File processing and saved-grid accounting only. No new playback, recording, mixer manipulation or model inference.'))
    if not passed:raise RuntimeError('Offline processing incomplete')
    requirements=read(root/'report/requirements.json')['requirements'];rows=[]
    physical={'B1-geometry','B1-moving-distance-room','Fig2-measured-DoA','Tier3-gate','Tier3-gate-recheck','Tier3-empirical-gate','Tier3-physical-speech'}
    for r in requirements:
        if r['id'] in physical:state='현장 자료 필요 · 이번 실행 범위 제외'
        elif r['id'] in ['C1-WOLF','C3-WOLF']:state='모델 실행 완료 · 사람 주석 평가 미완료'
        elif r['id']=='C3-audibility-review':state='선택적 독립 청취 검토 미수행'
        elif r['id']=='D-router':state='원 문서에 명시된 후속 연구'
        elif r['id']=='Figures':state='계산 가능한 그림 완료 · 실측 방향 그림 제외'
        elif r['status'] in ['completed','completed_synthetic','passed']:state='계산 완료'
        else:state='추가 확인 필요: '+r['status']
        rows.append(dict(id=r['id'],requirement=r['description'],current_scope_status=state,original_status=r['status'],interpretation=r.get('remaining','')))
    if any(r['current_scope_status'].startswith('추가 확인') for r in rows):raise RuntimeError('Unresolved computational requirement')
    with (out/'requirements_disposition.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(out/'requirements_disposition.json',rows)
    source=out/'source';source.mkdir(exist_ok=True)
    files=['offline_supplement.py','wolf_reference_review.py','offline_completion_report.py','fixed_layout_features.py','spatial.py','metrics.py','research_report.py','completion_report.py','research_charts.py','common.py']
    for name in files:shutil.copy2(Path(__file__).parent/name,source/name)
    dump(out/'source_hashes.json',{p.name:sha(p) for p in source.glob('*.py')})
    timestamp=datetime.now().astimezone().isoformat()
    dump(out/'completion.json',dict(status='completed',completed_at=timestamp,
        all_available_file_only_tasks_completed=True,all_original_guide_requirements_satisfied=False,
        new_audio_playback=False,new_audio_capture=False,mixer_changes=False,new_model_inference=False,
        known_prior_model_grids_complete=True,checks=len(checks),
        outputs=dict(saved_recordings=10,corrected_A3_cases=400,A3_subgroup_rows=24,A3_paired_subgroups=12,unknown_speaker_conditions=50,scientific_figures=4,review_candidates=4164,review_full_intervals=156),
        excluded=['New physical playback/capture','Independent source and microphone coordinates','Human WOLF reference annotations','Optional independent audibility review','Section 19 future architecture'],
        physical_stop_preserved=True,report='../completion_20261116/report/research_report.html'))
    links=[('전체 상세 보고서 · PDF','../completion_20261116/report/research_report.pdf'),('전체 상세 보고서 · HTML','../completion_20261116/report/research_report.html'),
        ('요구 사항별 완료 범위','requirements_disposition.csv'),('이번 작업의 입력·범위','scope.json'),('산출물 대응 확인','execution_audit.json'),
        ('보정된 대상 화자 추출 조건별 원표','statistics/tse_corrected_subgroups.csv'),('조건별 방법 차이와 신뢰구간','statistics/tse_paired_subgroups.json'),
        ('대상 화자 존재·부재 판별 점수','statistics/tse_absence_discrimination.csv'),('고정 전력 기준별 검출 비율','statistics/tse_absence_thresholds.csv'),
        ('미등록 화자 검출 50조건','statistics/unknown_speaker_detection.csv'),('기존 녹음의 공간 특징 그림','saved_recording_features/measured_channel_relations.pdf'),
        ('WOLF 독립 주석 검토 안내·양식','wolf_reference_review/index.html'),('WOLF 미검증 상태','wolf_reference_status/validation.json')]
    document='<!doctype html><html lang="ko"><meta charset="utf-8"><title>새 재생·녹음 없이 완료한 연구 분석</title><style>body{font:16px/1.8 sans-serif;max-width:1150px;margin:40px auto;padding:24px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #ddd}a{color:#14647b}img{max-width:100%}</style><h1>새 재생·녹음 없이 완료한 연구 분석</h1>'
    document+='<p>기존 녹음과 저장된 모델 결과만 사용한 계산·자료 정리를 완료했다. 새 재생·녹음·장치 설정 변경은 없었다. 공개 자료 및 합성 실험의 완료된 모델 추론을 반복하지 않았다.</p><p>원 설계 전체 완료와는 구분한다. 실제 거리·방·이동, 실측 좌표, 실제 음성 285조건, WOLF 사람 주석은 아직 충족되지 않았다. 기존 장비 배치와 현장 작업 중단 상태를 유지한다.</p>'
    document+='<ul>'+''.join('<li><a href="'+path+'">'+html.escape(label)+'</a></li>' for label,path in links)+'</ul>'
    document+='<h2>이번에 추가한 분석</h2><p>대상 화자 추출 400조건의 보정된 결과에서 24개 집계와 12개 paired 비교를 만들었다. 최대 유사도에 기반한 미등록 화자 검출 50조건을 정리했다. 중단 이전에 완료한 추가 순차 녹음 10건의 채널 레벨·시간차·위상·공분산을 계산했다. WOLF 4,164개 후보와 헤드셋 전체 구간 156개의 독립 검토 양식을 준비했으며, 빈 양식이 정답으로 승인되지 않도록 했다.</p>'
    for figure in read(out/'statistics/figures.json'):
        document+='<h2>'+html.escape(figure['title'])+'</h2><img src="statistics/'+figure['id']+'.svg"><p>'+html.escape(figure['caption'])+'</p>'
    document+='<h2>원 설계 요구 사항과 현재 완료 범위</h2><table><tr><th>ID</th><th>상태</th></tr>'+''.join('<tr><td>'+html.escape(r['id'])+'</td><td>'+html.escape(r['current_scope_status'])+'</td></tr>' for r in rows)+'</table><p>작성: '+timestamp+'</p></html>'
    (out/'index.html').write_text(document)
    print(json.dumps(dict(status='completed',checks=len(checks),report=str(out/'index.html'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);p.add_argument('--output',required=True);run(p.parse_args())
