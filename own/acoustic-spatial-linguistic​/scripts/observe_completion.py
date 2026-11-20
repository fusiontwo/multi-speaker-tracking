"""Read-only progress observer for the sequential completion queue."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',type=int,default=0);a=p.parse_args()
    if not 0<=a.wait<=55:p.error('--wait must be between 0 and 55 seconds')
    time.sleep(a.wait)
    root=Path(__file__).resolve().parents[1]/'results/completion_20261116'
    state=json.loads((root/'state.json').read_text());runner=json.loads((root/'runner.json').read_text())
    active=[(j,s) for j,s in state.items() if s['status']=='running']
    progress={'tracking':(len(list((root/'tracking').glob('*/result.json'))),585),
        'geometry_simulation':(len(list((root/'geometry_simulation').glob('*/result.json'))),600),
        'physical_speech_capture':(len(list((root/'physical_speech').glob('*/capture.json'))),285),
        'physical_speech_analysis':(len(list((root/'physical_speech').glob('*/result.json'))),285),
        'audio_format_diagnostic':(len(list((root/'audio_format_diagnostic').glob('*/*.json'))),82),
        'tse_amplitude_correction':(len(list((root/'tse_amplitude_correction').glob('*/result.json'))),400)}
    labels={'06_multisource_tracking':'이동·교차 화자 추적','07_empirical_output_gate':'현장 출력 측정',
        '07a_fixed_layout_features':'PCM 채널 관계 분석','07a2_physical_speech_capture':'실제 음성 녹음',
        '07a3_physical_speech_analysis':'실제 음성 분석','07b_geometry_simulation':'거리·방·이동 합성',
        '08_guide_slices':'실제 회의의 발화 길이·동시 화자 수 분석','08a_tse_amplitude_correction':'대상 화자 추출의 진폭 보정 후 재평가',
        '08b_review_pack':'원 응답 형식 판정 정리','08b2_audio_format_diagnostic':'오디오 언어 모델의 요청 형식 비교',
        '08c_supplementary_statistics':'추가 실험 통계 집계','09_completion_report':'최종 보고서 작성'}
    print(datetime.now().astimezone().isoformat(timespec='seconds'),runner['status'],flush=True)
    for job,s in active:
        metric=next((v for k,v in progress.items() if job.endswith(k)),None)
        print(labels.get(job,job),(' / '.join(map(str,metric))+' 완료') if metric else '실행 중',flush=True)
    problems=[(j,s['status'],s.get('reason')) for j,s in state.items() if s['status'] in ['failed','blocked']]
    if problems:print('실행 오류/의존 조건:',json.dumps(problems,ensure_ascii=False),flush=True)
    if runner['status']!='running':print('큐 종료: 최종 보고서의 검증 상태를 별도로 확인해야 합니다.',flush=True)


if __name__=='__main__':main()
