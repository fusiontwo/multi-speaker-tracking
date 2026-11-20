"""Detailed, evidence-linked Korean report for readers new to the project."""
import argparse
import base64
import csv
import fcntl
import hashlib
from datetime import datetime
import html
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from .common import dump
from .metrics import paired_cluster_ci
from .research_charts import build as build_charts,readcsv,mean


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default
def esc(x):return html.escape(str(x))
def number(x,digits=2):return '—' if x is None else f'{float(x):.{digits}f}'
def table(headers,rows):
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'


def build(root,prior,pdf=False):
    root=Path(root).resolve();prior=Path(prior).resolve();out=root/'report';out.mkdir(parents=True,exist_ok=True)
    report_lock=(out/'research_report.lock').open('w');fcntl.flock(report_lock,fcntl.LOCK_EX)
    data,figures=build_charts(root,prior);figures={f['id']:f for f in figures}
    offline=root.parent/'offline_completion_20261116'
    offline_stats=read(offline/'statistics/completion.json',{})
    offline_complete=read(offline/'completion.json',{})
    extension=root.parent/'extension_20261116'
    extension_complete=read(extension/'report/completion.json',{})
    figure_number=0
    def fig(key):
        nonlocal figure_number
        figure_number+=1
        f=figures[key];svg=(out/'research_figures'/(key+'.svg')).read_text();svg=svg[svg.index('<svg'):]
        return '<figure>'+svg+'<figcaption><strong>그림 '+str(figure_number)+'. '+esc(f['title'])+'</strong><br>'+esc(f['caption'])+'<br><span class="source">자료: '+esc(f['source'])+'</span></figcaption></figure>'
    def image(path,title,caption):
        nonlocal figure_number
        if not path.exists():return '<p class="pending">'+esc(title)+' — 전체 조건의 계산이 끝난 뒤 추가합니다.</p>'
        figure_number+=1
        encoded=base64.b64encode(path.read_bytes()).decode()
        return '<figure><img src="data:image/png;base64,'+encoded+'"><figcaption><strong>그림 '+str(figure_number)+'. '+esc(title)+'</strong><br>'+esc(caption)+'</figcaption></figure>'
    def offline_fig(key):
        nonlocal figure_number
        entry=next(f for f in read(offline/'statistics/figures.json',[]) if f['id']==key)
        figure_number+=1;svg=(offline/'statistics'/(key+'.svg')).read_text();svg=svg[svg.index('<svg'):]
        return '<figure>'+svg+'<figcaption><strong>그림 '+str(figure_number)+'. '+esc(entry['title'])+'</strong><br>'+esc(entry['caption'])+'<br><span class="source">자료: results/offline_completion_20261116/statistics/'+key+'</span></figcaption></figure>'
    def link(name,label=None):return '<a href="../../recovery_20261116/report/'+name+'.csv">'+esc(label or name+'.csv')+'</a>'
    highlights=data['result_highlights']
    def value(experiment,condition,metric):return next(float(r['value']) for r in highlights if (r['experiment'],r['condition'],r['metric'])==(experiment,condition,metric))
    ec=[r for r in data['diarization'] if r['dataset']=='notsofar_test' and r['count']=='unknown']
    co=[r for r in data['community1'] if r['split']=='test' and r['count']=='unknown'];meetings=len({r['cluster'] for r in ec})
    state=read(root/'state.json',{});runner=read(root/'runner.json',{});ended=runner.get('status')!='running'
    timestamp=datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
    b=[]
    def section(id,title):b.append('<section id="'+id+'"><h2>'+title+'</h2>')
    def end():b.append('</section>')
    b.append('<header><p class="eyebrow">실험 결과 상세 보고서 · '+timestamp+'</p><h1>다중 화자 음성 복원과 화자 할당</h1><p class="subtitle">음색 정보, 다중 마이크 공간 정보, 언어 문맥을 이용한 방법의 비교</p><p class="status">'+
        ('추가 자동 실행 종료 후 작성한 판본' if ended else '진행 중 판본: 완료된 실험의 결과를 분석하며, 추가 계산은 계속 진행 중')+
        ' · 원 설계 문서의 모든 실측 조건이 충족되었다는 뜻은 아닙니다.</p></header>')
    if extension_complete:
        b.append('<p class="status"><strong>최신 추가 실행:</strong> 독립 평가 회의 129개, 다른 화자의 clean 자료, 측정 응답 합성음의 2·4·8·16채널 신경망 비교, 공통 모델의 여덟 특징 조합, 개발 자료에서 고정한 신뢰도·검출 기준의 평가를 완료했다. <a href="#extension">14절에 새 결과·그래프·남은 범위를 상세히 정리했다.</a> 1–13절은 앞선 실행 결과와 정정 이력이다. 새 재생·녹음은 계속 중단되어 있다.</p>')
        new=read(extension/'report/summaries.json')
        lookup=lambda key,name:next(r for r in new[key] if r['condition']==name)
        conf={r['condition']:r for r in new['confidence']}
        present=[r for r in new['A3'] if r['target_present']]
        tse_value=lambda method:float(np.average([r['wer'] for r in present if r['method']==method],weights=[r['n'] for r in present if r['method']==method]))*100
        b.append('<h2 style="break-before:auto;margin-top:32px">이번 추가 평가의 주요 수치</h2>')
        b.append(table(['비교','새 평가 결과','해석 범위'],[
            ['문맥 교정과 수락 기준',f"WDER: 교정 전 {conf['before']['wder']*100:.2f}% → 모두 적용 {conf['unconditional']['wder']*100:.2f}% → 기준 적용 {conf['gated']['wder']*100:.2f}%",'129개 회의. 정답과 단어가 대응된 인식 단어의 화자 오류이며, 누락·인식 오류 전체를 뜻하지 않는다.'],
            ['기존 A/S/L 파이프라인',f"cpWER: A+S {lookup('D','A+S')['cpwer']*100:.2f}%, A+S+L {lookup('D','A+S+L')['cpwer']*100:.2f}%",'129개 평가 회의의 516개 고정 구간. 평균과 대응 차이 신뢰구간은 14.7–14.8절 참조.'],
            ['같은 학습 모델의 특징 제거',f"cpWER: A+S {lookup('common','A+S_unknown')['cpwer']*100:.2f}%, A+S+L {lookup('common','A+S+L_unknown')['cpwer']*100:.2f}%",'같은 가중치·전사·시간·군집 기준. 화자 수 미제공. 기존 파이프라인과는 별도 구조의 비교다.'],
            ['같은 신경망의 채널 수 비교',f"대상 WER: 2채널 MVDR {lookup('neural','mvdr_2ch')['wer']*100:.2f}%, 16채널 MVDR {lookup('neural','mvdr_16ch')['wer']*100:.2f}%",'같은 200개 측정 응답 합성 혼합. 정답을 이용한 출력 스트림 대응은 채점용이다.'],
            ['독립 화자 자료의 대상 추출',f"대상 WER: SpeakerBeam {tse_value('speakerbeam'):.2f}%, 분리 후 등록음 선택 {tse_value('blind_css_enrollment_selection'):.2f}%",'동일 진폭 처리, 대상 존재 200조건, 5개 화자 조합. 부재 검출과 불확실성은 별도로 평가했다.']]))
        b.append(table(['오디오 모델 출력 형식의 영향','새 평가 결과','해석 범위'],[['같은 원음, 다른 출력 요청',f"단어 Recall: 화자별 JSON {lookup('C3_format','primary_strict_turn_schema')['lexical_recall']*100:.2f}%, 일반 전사 {lookup('C3_format','official_plain')['lexical_recall']*100:.2f}%, 단일 text JSON {lookup('C3_format','single_text_json')['lexical_recall']*100:.2f}%",'129개 회의의 첫 고정 구간. 단어 순서·화자 ID를 제외한 다중집합 지표이며 정식 화자별 전사 점수와 다르다. 14.6절 참조.']]))
        b.append('<p>이 표의 행들은 자료·참조 신호·처리 구조가 서로 다르다. 행 사이의 숫자를 하나의 모델 순위로 비교하지 않는다. 상세 분석과 새 그래프는 14절에 있고, 실제 장비 실측과 WOLF의 독립적인 사람 주석은 여전히 미충족이다.</p>')
    elif offline_complete:
        b.append('<p class="status"><strong>최신 작업 범위:</strong> 사용자 요청에 따라 새 재생·녹음과 장치 설정 변경을 중단한 상태에서, 기존 파일만을 이용한 추가 분석과 보고서 정리를 완료했다. 앞서 완료한 모델 실험은 반복하지 않았다. 실제 음원 좌표·새 현장 녹음·독립적인 사람 주석이 필요한 항목은 원 설계의 미충족 조건으로 남아 있다.</p>')
    b.append('<nav><strong>목차</strong><ol>'+''.join('<li><a href="#'+a+'">'+c+'</a></li>' for a,c in [
        ('question','연구 질문과 결과의 해석'),('design','자료와 실험 설계'),('metrics','평가 지표와 집계 원칙'),
        ('acoustic','음색 정보: 화자 식별·화자 분할·대상 화자 추출'),('spatial','공간 정보: 분리·방향 추정·추적'),
        ('language','언어 정보: 문맥 교정·오류 탐지·오디오 언어 모델'),('fusion','정보 결합: 평균 성능·누락 복구·화자별 오류·비용'),
        ('wolf','WOLF 추가 실험과 정답 주석의 한계'),('physical','현재 UMA-16 배치에서의 실측'),
        ('statistics','통계적 불확실성과 일반화 범위'),('limitations','해석상 제한과 남은 연구'),('reproduce','재현 자료·원표·참고 자료')]+([('offline','새 재생·녹음 없이 완료한 추가 작업')] if offline_complete else [])+([('extension','독립 평가·신뢰도 보정·신경망 채널 비교·공통 모델')] if extension_complete else []))+'</ol></nav>')
    section('question','1. 연구 질문과 '+('앞선 실행의 판단' if extension_complete else '현재까지의 판단'))
    b.append('<p>이 연구는 8~10명 이상이 참여하는 대화에서 <strong>무슨 말을 했는지</strong>와 <strong>누가 말했는지</strong>를 함께 복원하는 문제를 다룬다. 전체 참여자 수가 많다는 사실과 여러 사람이 동시에 발화한다는 사실은 구분해야 한다. 예를 들어 10명이 참여하더라도 대부분의 시점에는 1명만 말할 수 있고, 짧은 구간에서 2~3명의 발화가 겹칠 수 있다. 전자는 화자 식별 후보의 증가, 후자는 혼합 음성의 분리와 누락 문제를 주로 유발한다.</p>')
    b.append('<p>용어를 먼저 구분한다. <strong>자동 음성 인식(ASR)</strong>은 음성을 단어로 전사하는 작업이다. <strong>음성 분리(speech separation)</strong>는 겹친 파형에서 음원별 파형을 추정하는 작업이고, <strong>화자 분할(speaker diarization)</strong>은 시간축에 “누가 언제 말했는가”를 표시하는 작업이다. <strong>화자 식별</strong>은 등록된 후보 중 신원을 고르는 것이며, <strong>화자 검증</strong>은 두 음성이 같은 사람인지 판단하는 것이다. 이 과제들은 서로 관련되지만 하나의 성공이 다른 과제의 성공을 보장하지 않는다.</p>')
    b.append('<p>비교한 정보는 세 종류다. <strong>A(acoustic identity)</strong>는 음색을 요약한 화자 임베딩을 이용한다. <strong>S(spatial information)</strong>는 서로 다른 마이크에서 관측한 위상·시간차·공분산을 이용한다. <strong>L(linguistic context)</strong>은 전사된 발화와 앞뒤 대화 문맥을 이용한다. 이 구분은 시스템에 추가로 제공하는 정보의 구분이며, A나 S를 사용하는 시스템에 언어적 사전 지식이 전혀 없다는 뜻은 아니다. 공통 음성 인식기 자체에도 학습된 언어 정보가 포함되어 있다.</p>')
    raw=value('LibriCSS test','raw_mono','WER (%)');mc=value('LibriCSS test','css_mc_mvdr','WER (%)')
    b.append(table(['질문','현재 결과','판단 범위'],[
        ['공간 처리가 전사 오류를 줄이는가?',f'LibriCSS 공식 test WER: {raw:.2f}% → {mc:.2f}%', '이 데이터와 구현에서 다중 채널 처리의 이득을 확인했다. 실제 UMA-16 실측 오차를 뜻하지 않는다.'],
        ['화자 임베딩과 군집화만으로 실제 회의의 화자를 충분히 구분하는가?',f'NOTSOFAR test DER: ECAPA/AHC {mean(ec,"der",100):.2f}%, Community-1 {mean(co,"der",100):.2f}%', '전용 화자 분할 모델의 필요성을 보여주는 구현 비교다. 모델 구조와 학습량의 효과를 분리한 인과 실험은 아니다.'],
        ['언어 문맥을 추가하면 항상 좋아지는가?',f'A+S cpWER {value("D A/S/L","A+S","cpWER (%)"):.2f}%, A+S+L {value("D A/S/L","A+S+L","cpWER (%)"):.2f}%', '현재 개발 표본에서는 언어 교정의 일관된 추가 이득을 확인하지 못했다.'],
        ['ALM이 겹친 발화를 직접 안정적으로 전사하는가?','본 조건에서는 전사 대신 메타데이터를 출력하는 사례가 많음','출력 형식 불이행과 음향 인식 오류가 섞여 있다. 일반적인 모델 능력으로 확대 해석하지 않는다.'],
        ['현재 장치의 실제 방향 오차와 10개 출력의 동시 발화를 검증했는가?',('중단 전 완료한 마지막 잡음 신호 검사는 2/10 통과. 실제 285조건 음성 녹음은 0건.' if offline_stats else ('식별 신호 검증 통과 '+str(read(root/'empirical_output_gate/result.json',{}).get('accepted',0))+'/10. 실제 285조건 음성 녹음은 실행하지 못함.' if read(root/'physical_speech/completion.json',{}).get('status')=='blocked_failed_probe_gate' else '실측 좌표 없음. 재생 측정 결과는 9절 참조.')),'도식은 대략적인 배치이며 각도 정답이나 USB 장치 대응으로 사용하지 않는다.']]))
    if (root/'tse_amplitude_correction/completion.json').exists():b.append('<p><strong>초기 결과에 대한 중요한 정정:</strong> SpeakerBeam 출력의 진폭 처리를 바로잡자 평균 대상 WER가 237.68%에서 42.71%로 바뀌었다. 같은 처리를 적용한 비교 방법은 36.85%였다. 또한 ALM의 복잡한 화자별 출력 형식과 일반 전사 요청은 결과가 크게 달랐다. 초기 점수만으로 두 모델의 음성 처리 능력을 판단하면 안 되며, 4.3절과 6.3절의 보정·사후 비교를 함께 읽어야 한다.</p>')
    b.append('<p>'+('앞선 실행에서는 ' if extension_complete else '현 시점의 가장 분명한 결과는 ')+ '<strong>공간 처리가 특정 전사 과제에서 유효하며, 언어 처리를 항상 적용하는 전략은 이 실험에서 뒷받침되지 않는다</strong>는 판단을 얻었다. 그러나 이 결과만으로 “A·S·L을 결합한 최종 시스템이 검증되었다”고 말할 수는 없다. '+('추가 평가의 결과와 신뢰도 기준을 적용한 교정은 14절에 제시했다. 앞선 결과와 새 결과는 자료·평가 범위를 구분하여 읽어야 한다.' if extension_complete else '조건별 오류와 계산 비용을 이용해 처리 방법을 선택하는 정책은 아직 후속 연구다.')+'</p>');end()
    section('design','2. 자료와 실험 설계')
    b.append('<h3>2.1 공개 녹음, 합성 혼합, 실제 장치 녹음의 구분</h3><p>세 종류의 증거를 구분했다. 공개 녹음의 벤치마크는 제공된 정답과 평가 규칙을 사용한다. 통제 합성은 알려진 원음을 혼합해 화자 수·겹침·상대 음량을 바꾼다. 실제 장치 실험은 USB 스피커에서 출력된 소리가 UMA-16 녹음에 도착했는지를 별도로 확인해야 한다. 디지털 파일을 만들거나 재생 프로그램이 정상 종료한 사실만으로 실제 다화자 녹음이 성립하지는 않는다.</p>')
    b.append(table(['자료','실행 범위','주요 용도','해석상 제한'],[
        ['LibriCSS','dev 71 + test 644 공식 구간, 3방법 = 2,145개 방법별 점수','단일 채널과 다중 채널 음성 분리의 전사 성능','재생 기반 대화 자료이며 8명이 계속 동시에 말하는 자료가 아니다.'],
        ['NOTSOFAR','dev 129 + test 386 = 515개 장치 녹음','실제 회의의 화자 분할·음성 인식·언어 교정',f'test {meetings}개 회의에 여러 장치 녹음이 포함되어 장치 관측은 독립 표본이 아니다.'],
        ['WOLF','초기 헤드셋 식별 실험 + 로컬 녹음 14개에서 중앙 120초씩 추가 평가','다수 참여자 환경의 음색·텍스트·오디오 언어 모델','별도 사람 주석 없음. 헤드셋 자동 전사는 누설과 인식 오류를 포함할 수 있다.'],
        ['RealMAN','val/test 네 방에서 선택한 실제 녹음 689개, 9/32채널과 시간 추적 비교','정지·이동 음원의 방향 추정','단일 음원 실측 자료이며 실제 다화자 화자 분할 검증과 구분한다.'],
        ['MCoRec','선택한 audio-only 녹음 25개','다른 대화 환경에서의 화자 분할 보조 평가','비디오를 사용하지 않았고 전체 공식 과제를 재현했다는 의미가 아니다.'],
        ['LibriSpeech dev-clean + 측정 전달응답','음색 실험 23,125 trial, 대상 추출 400조건, 공간 처리 4,000조건 등','정답 원음이 알려진 통제 혼합','개발용 자료와 반복된 화자 조합이다. 조건 수를 독립 화자 수로 세지 않는다.'],
        ['명목 배열 좌표를 사용한 추가 합성','이동·교차 추적 585조건, 거리·방·이동 민감도 600조건','실제 배치를 유지하면서 공간 가정의 영향을 보완 평가','생성한 좌표·단순화한 반사 모델의 결과다. 실제 위치 변경 실험이 아니다.'],
        ['자체 UMA-16','현재 10개 스피커 배치를 유지한 순차·동시 출력 측정','채널 응답과 재생 유효성, 조건부 실제 음성 녹음','정확한 음원 좌표·실제 PCM 채널 대응의 독립 검증이 없다.']]))
    b.append('<h3>2.2 통제 변수</h3><p><strong>N</strong>은 세션에 등장하는 전체 화자 수, <strong>K(t)</strong>는 특정 시점에 발화 중인 화자 수다. 단, 초기 임베딩 실험의 N은 등록된 식별 후보의 수이므로 실제 시간축에 N명이 등장하는 세션 실험과 다르다. 시간축 합성에서는 N={4,8,10}, 최대 K={1,2,3}, 지원 구간 겹침 비율 0/20/40/60%, SIR −5/0/+5 dB를 사용하고 유효한 조건을 화자 조합 5회씩 반복했다. K=1에 간섭 SIR을 적용하는 식의 무효 조합은 제외했다.</p>')
    b.append('<p>겹침은 전체 시간 대비 비율 <em>O_total</em>과 발화가 존재하는 시간 대비 비율 <em>O_speech</em>를 구분한다. 합성에서 음원을 재생하도록 설정한 시간 구간이 겹치더라도 원음 내부에 쉼이 있으면 실제 음성 활동의 겹침은 작아질 수 있다. 보고서와 원자료는 이 둘을 동일한 정답으로 취급하지 않는다. <strong>SIR(signal-to-interference ratio)</strong>은 대상 음성과 간섭 음성의 에너지 비율이다. 디지털 원음의 비율, 측정 전달응답을 적용한 기준 마이크의 비율, 실제 방에서 수신한 비율을 구분한다.</p>')
    b.append('<h3>2.3 비교의 공정성</h3><p>같은 혼합과 같은 참조 음성을 사용하는 쌍 비교를 우선했다. 화자 수를 알고 군집화하는 조건은 정답 정보를 제공한 조건으로, 화자 수를 추정하는 조건과 분리했다. 정답 음원 방향·공분산·출력 스트림 선택을 사용하는 <em>oracle</em> 비교도 실제 추정 조건과 구분한다. 모델 용량과 학습 데이터가 서로 다르므로, 성능 차이를 특정 정보 종류 하나의 순수한 효과로 해석하지 않는다.</p>')
    b.append('<h3>2.4 주요 모델과 실행 설정</h3>')
    b.append(table(['역할','모델·방법','고정한 설정'],[
        ['공통 음성 인식','Whisper large-v3-turbo / faster-whisper','CUDA float16, 영어 지정, beam size 5, temperature 0, 단어 시간 출력, VAD 사용, 이전 전사 문맥 사용 안 함'],
        ['음성 활동·화자 임베딩','Silero VAD / ECAPA-TDNN','16 kHz 입력. 일반 원음 기준 군집화는 최대 3초 음성에서 임베딩을 추출하고 1.5초 단위로 할당'],
        ['단순 화자 분할 기준','평균 연결 AHC','코사인 거리, 일반 원음 기준 임계값 0.65. 정답 화자 수 제공 조건에서는 고정 군집 수를 사용. 분리·추적의 세부 설정은 각 실행 protocol.json에 기록'],
        ['전용 화자 분할','pyannote Community-1 / SortFormer','Community-1은 겹침 허용 출력, SortFormer는 사용 체크포인트의 4화자 슬롯 유지'],
        ['대상 화자 추출','SpeakerBeam','공개 8 kHz·2음원 예제 모델. 3음원은 범위 외 스트레스 조건으로 구분'],
        ['텍스트 언어 모델','Qwen2.5-3B-Instruct','고정 로컬 모델, float16, 표본추출 없는 생성. 전사와 시간을 고정한 화자 ID 교정'],
        ['오디오 언어 모델','Qwen2-Audio-7B-Instruct','4-bit NF4, 표본추출 없는 생성, 최대 384 출력 토큰. 음성 직접 입력과 ASR 힌트 조건 구분']]))
    b.append('<p>모델 경로와 버전, 각 실행에 사용한 소스 사본 및 SHA-256, 원 입력과 원 출력은 실행 디렉터리에 보존한다. 위 표는 공통 설정이며 모델별 전처리의 모든 내부 기본값이 같다는 뜻은 아니다. 예를 들어 7채널 신경망 분리와 16채널 분석적 빔포밍은 입력 구조가 다르고, 일부 비교에는 정답 출력 선택이 포함된다.</p>');end()
    section('metrics','3. 평가 지표와 집계 원칙')
    b.append(table(['지표','정의','이 보고서에서의 주의점'],[
        ['WER: 단어 오류율','(대치 + 누락 + 삽입 단어 수) / 정답 단어 수. 낮을수록 좋다.','삽입이 많으면 100%를 넘을 수 있다. LibriCSS의 전체 단어 가중 점수와 개발 구간별 평균은 집계 방식이 다르다.'],
        ['cpWER: 화자별 연결 전사의 최소 순열 WER','화자 ID의 이름을 최적으로 대응시킨 뒤 화자별 전사 오류를 계산한다.','누가 말했는지와 무엇을 말했는지의 오류를 함께 반영한다. 임의의 화자 번호 자체는 오류로 세지 않는다.'],
        ['tcpWER','시간 제약을 적용한 화자별 최소 순열 WER','NOTSOFAR 비교에서는 5초 collar와 지정된 정규화를 사용했다. DER의 0 ms collar와 혼동하지 않는다.'],
        ['DER: 화자 분할 오류율','(음성 누락 시간 + 비음성 오검출 시간 + 화자 혼동 시간) / 정답 화자 시간','주 평가에서는 0 ms collar, 겹침 포함. 겹친 시간은 여러 화자의 정답 시간으로 계산된다.'],
        ['JER: 화자별 Jaccard 오류','각 화자의 정답·예측 발화 시간의 교집합과 합집합으로 계산하는 오류','발화량이 큰 화자의 영향이 큰 전체 DER와 다른 관점을 제공한다.'],
        ['WDER: 단어의 화자 할당 오류','정답과 매칭된 ASR 단어 중 화자 ID가 잘못 할당된 비율','매칭되지 않은 단어는 이 보조 지표의 분모에 들어가지 않으므로 매칭률을 함께 본다.'],
        ['EER / minDCF','화자 검증의 오수락·오거절 균형점 / 사전 확률과 비용을 반영한 최소 검출 비용','등록 후보 식별 정확도와 다른 지표다. 분위별 EER 평균과 전체 trial의 EER도 다르다.'],
        ['SI-SDRi','배율에 불변인 신호 대 왜곡비의 입력 혼합 대비 개선량. 단위 dB, 높을수록 좋다.','출력 진폭의 적절성이나 올바른 화자 검출을 보장하지 않는다. 무음 출력에서 정의되지 않는 값을 임의의 좋은 값으로 채우지 않는다.'],
        ['STOI / PESQ','참조 음성을 이용한 명료도 예측 / 지각 음질 예측 지표. 높을수록 좋다.','참조 신호와 표본화율의 영향을 받는 객관적 대리 지표다. 사람이 이해한 단어 비율이나 실제 청취 품질 설문과 동일하지 않다.'],
        ['방위각 MAE / Recall@10°, @20°','각도의 원형 거리를 이용한 평균 절대 오차 / 허용 각도 안에 들어오는 비율','독립적인 좌표 정답이 있어야 실제 방향 오차를 계산할 수 있다.'],
        ['발화 복구·손상','기존 오류 발화 중 성공 조건을 만족하게 된 비율 / 기존 성공 발화를 실패하게 만든 비율','결합 실험의 성공 조건은 화자 대응 일치, 발화 WER≤0.2, 시간 IoU≥0.5다.'],
        ['RTF / 처리 시간','처리 시간 / 입력 오디오 시간, 또는 초 단위 경과 시간','모델 로딩·공통 ASR·분리 비용의 포함 범위를 구분한다. 공유 호스트 측정이며 격리된 속도 측정이 아니다.']]))
    b.append('<p>평균 오류율만으로 모든 사용자의 경험을 설명할 수 없으므로, 발화량 50단어 이상인 화자에 대해 최악 오류와 오류가 큰 상위 20% 화자의 평균도 계산했다. 불확실성은 같은 회의나 화자 조합의 관측을 묶어 다시 추출하는 <strong>군집 부트스트랩</strong>으로 평가한다. 한 회의의 여러 장치나 여러 짧은 구간을 독립 표본처럼 세지 않는다.</p>');end()
    section('acoustic','4. 음색 정보: 화자 식별, 화자 분할, 대상 화자 추출')
    b.append('<h3>4.1 화자 임베딩의 견고성</h3><p>ECAPA-TDNN으로 등록 음성과 질의 음성의 임베딩을 만들었다. clean 조건은 서로 다른 원본 발화 파일을 등록과 질의로 나누어 직접적인 파형 재사용을 피했다. 후보 수, 동시 음원 수, 길이, SIR, 간섭 지원 비율과 등록 임베딩의 유사도 분위수를 바꾸었다. WOLF 헤드셋 음성에는 다른 참여자의 누설 가능성이 있으므로 clean 검증과 별도로 해석한다.</p>')
    identity=[]
    for duration in [.5,1,2,4,8]:
        values=[]
        for k in [1,2,3]:
            rr=[r for r in data['clean_identity'] if r['N']==10 and r['duration']==duration and r['K']==k and (k==1 or (r['SIR']==0 and r['imposed_overlap']==.4))]
            values.append(number(mean(rr,'eer',100)))
        identity.append([duration,*values])
    b.append(fig('02_identity'));b.append(table(['질의 길이 (초)','K=1 EER (%)','K=2 EER (%)','K=3 EER (%)'],identity))
    b.append('<p>이 표는 후보 10명이라는 식별 부담을 고정하고 입력 길이와 혼합의 영향을 비교한다. K=2/3의 임베딩은 한 사람의 음색만을 대표한다고 가정할 수 없다. 따라서 “혼합 임베딩이 얼마나 이동했는가”는 목표 화자를 정한 보조 분석이며, 그것만으로 화자 식별이나 분리가 성공했다고 판단하지 않는다. 전체 N·SIR·유사도 조건은 '+link('clean_identity')+'에 있다.</p>')
    if offline_stats:
        b.append(offline_fig('unknown_speaker_detection'))
        unknown=readcsv(offline/'statistics/unknown_speaker_detection.csv')
        b.append(table(['자료','길이 (초)','등록 / 미등록 조건 수','EER (%)','minDCF'],[
            ['Clean' if r['source']=='clean_identity' else 'WOLF · 미검증',r['duration'],f"{int(r['n_known'])} / {int(r['n_unknown'])}",number(r['eer']*100),number(r['min_dcf'],3)]
            for r in unknown if r['N']==10]))
        b.append('<p>위 표는 등록 후보 10명 조건의 미등록 화자 검출이다. 최대 코사인 유사도가 높으면 등록 화자라고 판단한다. minDCF는 대상 사전확률 0.01, 오수락·오거절 비용 각각 1로 계산한 정규화 최소 검출 비용이다. 모든 임곗값을 같은 평가 표본에서 살펴보는 기술 통계이므로, 독립 개발 자료에서 고정한 운용 임곗값의 성능을 의미하지 않는다. WOLF의 헤드셋 누설과 세션 간 신원 불확실성은 이 분석에도 적용된다.</p>')
    b.append('<h3>4.2 실제 회의의 화자 분할</h3><p>음성 활동 검출(VAD)→ECAPA→응집형 계층적 군집화(AHC), pyannote Community-1, SortFormer를 비교했다. 첫 방법은 음색 기반의 단순 기준 시스템이며 겹친 화자를 동시에 검출하는 전용 구조가 아니다. Community-1은 일반적인 겹침 허용 화자 분할 출력을 평가했고, SortFormer는 사용한 체크포인트의 최대 4개 화자 슬롯을 유지했다. 정답 화자 수를 잘라 모델의 한도에 맞추지 않았다.</p>')
    b.append(fig('03_diarization'));rows=[]
    for model,records in [('ECAPA/AHC',data['diarization']),('Community-1',data['community1'])]:
        for count in ['unknown','known']:
            rr=[r for r in records if r.get('dataset')=='notsofar_test' or r.get('split')=='test'];rr=[r for r in rr if r['count']==count]
            rows.append([model,'미제공' if count=='unknown' else '정답 제공',len(rr),number(mean(rr,'der',100)),number(mean(rr,'jer',100)),number(mean(rr,'cpwer',100)),number(mean(rr,'speaker_count_error'))])
    b.append(table(['방법','화자 수','장치 녹음 수','DER (%)','JER (%)','cpWER (%)','예측 수 − 정답 수'],rows))
    officialrows=[]
    for split,label in [('dev','개발'),('test','평가')]:
        rr=[r for r in data['notsofar_official_asr'] if r['split']==split]
        officialrows.append([label,len(rr),len({r['meeting'] for r in rr}),number(100*sum(r['errors'] for r in rr)/sum(r['reference_words'] for r in rr))])
    b.append(table(['NOTSOFAR 분할','장치 녹음 수','회의 수','단일 기준 채널 tcORC-WER (%)'],officialrows))
    b.append('<p>tcORC-WER는 시간 제약을 두고 정답 발화를 인식 출력에 최적으로 대응시킨 전사 지표다. 단일 기준 채널 ASR의 전체 단어 가중 점수이며, 예측 화자 ID의 정확도를 평가하는 cpWER와 다르다. 현재 원음의 전사 오류와 화자 할당 오류가 각각 얼마나 큰지 구분하는 데 사용한다.</p>')
    mcrows=[]
    for count in ['unknown','known']:
        rr=[r for r in data['diarization'] if r['dataset']=='mcorec_dev' and r['count']==count]
        mcrows.append(['미제공' if count=='unknown' else '정답 제공',len(rr),number(mean(rr,'der',100)),number(mean(rr,'cpwer',100))])
    b.append(table(['MCoRec 화자 수','선택 녹음 수','평균 DER (%)','평균 cpWER (%)'],mcrows))
    b.append('<p>MCoRec의 25개 audio-only 녹음에서는 동일한 ECAPA/AHC 기준 시스템의 오류가 높았다. 영상 정보를 사용하지 않은 선택 표본의 교차 자료 평가이며, 전체 공식 멀티모달 과제나 별도 최적화한 모델과의 비교가 아니다. NOTSOFAR에서 관찰한 성능이 다른 대화 환경에 그대로 이전된다고 가정할 수 없음을 보여준다.</p>')
    b.append(f'<p>화자 수 미제공 조건에서 ECAPA/AHC와 Community-1의 평균 DER는 각각 {mean(ec,"der",100):.2f}%, {mean(co,"der",100):.2f}%였다. 이 차이는 실제 회의에서 단순 임베딩 군집화 기준 시스템이 충분하지 않음을 보여준다. 다만 다른 구조·학습 데이터·겹침 처리 능력이 동시에 달라졌으므로 “음색 정보 자체가 무용하다”는 결론은 아니다. SortFormer는 지원 범위 내외의 녹음을 나눠 읽어야 하며, 서로 다른 화자 수 집단 사이의 차이를 화자 수 하나의 인과 효과로 해석하지 않는다.</p>')
    b.append('<p>발화 길이, 순간 활성 화자 수, 발화량 불균형에 대한 추가 분해는 저장된 동일 예측을 사용한다. 전체 녹음에서 결정한 화자 대응을 유지해 각 구간에서 다시 유리하게 대응시키는 문제를 피했다. 집계 결과는 <a href="../guide_slices/summary.json">구간별 분석 원자료</a>에 기록한다.</p>')
    if '20_diarization_slices' in figures:
        b.append(fig('20_diarization_slices'))
        slices=read(root/'guide_slices/summary.json')['time_slices'];krows=[]
        for k in range(1,7):
            selected=[r for r in slices if r['split']=='test' and r['slice']=='instantaneous_active_speakers' and r['value']==str(k)]
            source=next(r for r in selected if r['model']=='ECAPA' and r['count']=='unknown')
            values=[next(r['der'] for r in selected if r['model']==m and r['count']==c)*100 for m,c in [('ECAPA','unknown'),('Community1','unknown'),('SortFormer','fixed_4_slots')]]
            krows.append([k,source['meeting_clusters'],number(source['reference_speaker_seconds']),*[number(v) for v in values]])
        b.append(table(['순간 화자 수 K','해당 회의 수','정답 화자 시간 (초)','ECAPA DER (%)','Community-1 DER (%)','SortFormer DER (%)'],krows))
        b.append('<p>순간 화자 수가 증가할수록 세 방법의 오류가 커졌다. Community-1의 화자 시간 가중 DER는 K=1에서 10.50%, K=2에서 35.35%, K=3에서 47.93%였다. 다만 K=6은 8개 회의의 55.02 화자·초만 포함하므로 K=1의 93,805.70 화자·초와 추정의 안정성이 다르다. 이 표는 전체 회의의 평균 DER와 집계 가중치가 다르며, 무발화 K=0에서의 오검출 시간은 원표에 별도로 보존했다.</p>')
        recordings=readcsv(root/'guide_slices/recording_slices.csv');imbalancerows=[]
        for lower,upper,label in [(0,.25,'≤25%'),(.25,.4,'25–40%'),(.4,.6,'40–60%'),(.6,1.001,'>60%')]:
            for model,count,modelname in [('ECAPA','unknown','ECAPA/AHC'),('Community1','unknown','Community-1'),('SortFormer','fixed_4_slots','SortFormer (4슬롯)')]:
                rr=[r for r in recordings if r['split']=='test' and r['model']==model and r['count']==count and r['largest_speaker_word_share'] is not None and lower<r['largest_speaker_word_share']<=upper]
                imbalancerows.append([label,modelname,len(rr),len({r['meeting'] for r in rr}),number(mean(rr,'der',100)),number(mean(rr,'cpwer',100))])
        b.append(table(['가장 많이 말한 화자의 단어 비중','방법','장치 녹음 수','회의 수','평균 DER (%)','평균 cpWER (%)'],imbalancerows))
        b.append('<p>발화량 불균형 표는 한 화자가 대화 단어의 얼마를 차지하는지에 따라 나눈 기술 통계다. 화자 수, 겹침, 회의 난도도 동시에 달라질 수 있으므로 발화량 불균형의 독립적인 인과 효과는 아니다. 같은 회의의 여러 장치가 포함되어 장치 녹음 수를 독립 회의 수로 해석하지 않는다.</p>')
    b.append('<h3>4.3 대상 화자 추출과 진폭 처리 정정</h3><p>SpeakerBeam은 등록 음성을 조건으로 대상 음원을 추출한다. 비교 방법은 단일 채널 음성 분리 후 등록 임베딩과 가장 가까운 출력을 선택한다. K=2/3, SIR −10/−5/0/+5/+10 dB, 등록 길이 1/3/5/10초, 대상 화자 존재·부재를 화자 조합 5회에 걸쳐 평가했다. 사용한 SpeakerBeam 예제 체크포인트는 8 kHz·2음원 조건의 모델이며 K=3은 지원 범위를 넓힌 시험이다.</p>')
    b.append(fig('04_tse'))
    b.append('<p><strong>정정이 필요한 부분:</strong> 원시 출력의 진폭이 모델마다 크게 달랐다. 배율에 불변인 SI-SDRi와 달리, 그 파형을 그대로 입력한 ASR의 WER와 출력/입력 절대 전력비는 진폭의 영향을 받는다. 공식 SpeakerBeam 평가 코드는 저장할 음성의 최대 진폭을 혼합 음성에 맞추지만 초기 연결에서는 이 처리가 없었다. 따라서 초기 target WER와 대상 부재 에너지 판정을 모델의 우열이나 검출 성능으로 결론 내리는 것을 보류한다.</p>')
    amplitude=read(root/'tse_amplitude_correction/summary.json',[])
    if amplitude:
        if '14_tse_corrected' in figures:b.append(fig('14_tse_corrected'))
        if '21_tse_factors' in figures:b.append(fig('21_tse_factors'))
        b.append(table(['방법','대상 존재 조건','진폭 처리 전 평균 WER (%)','동일 최대 진폭 처리 후 평균 WER (%)','대상 부재: 혼합 투영 전력 >−20 dB'],
            [[{'speakerbeam':'SpeakerBeam','blind_css_enrollment_selection':'단일 채널 분리 + 등록음 선택'}[r['method']],r['present'],number(r['original_mean_target_wer']*100),number(r['normalized_mean_target_wer']*100),f"{r['absent_projected_energy_positive']['-20']}/{r['absent']}"] for r in amplitude]))
        corrected=[read(p) for p in (root/'tse_amplitude_correction').glob('*/result.json')]
        comparison=paired_cluster_ci([dict(cluster=r['repeat'],delta=r['metrics']['speakerbeam']['normalized_target_wer']['wer']-r['metrics']['blind_css_enrollment_selection']['normalized_target_wer']['wer']) for r in corrected if r['target_present']],'delta','cluster')
        if offline_stats:comparison=next(r for r in read(offline/'statistics/tse_paired_subgroups.json') if r['factor']=='all')
        ci=comparison['ci95']
        b.append(f'<p>동일한 진폭 처리 후 SpeakerBeam의 평균 대상 WER는 42.71%, 분리 후 등록음으로 선택한 방법은 36.85%였다. 두 방법의 쌍 차이(SpeakerBeam − 비교 방법)는 {comparison["mean"]*100:.2f} 퍼센트포인트, 화자 조합 5개를 기준으로 한 95% 부트스트랩 구간은 [{ci[0]*100:.2f}, {ci[1]*100:.2f}]였다. 이 구간은 0을 포함하고 폭도 넓어, 5개 화자 조합만으로 두 방법의 일관된 우열을 확정할 수 없다. 특히 SpeakerBeam의 초기 237.68%를 보정 후 42.71%와 구분해야 한다. 초기 ASR 실패를 추출 모델의 본질적인 한계로 해석한 결론은 사용할 수 없다. 추출 파형 자체를 다시 생성한 결과가 아니라 동일 파형의 후속 ASR 입력 진폭을 바로잡은 결과다.</p>')
        b.append('<p>대상 부재 조건에서도 혼합 투영 전력 −20 dB 기준을 넘은 출력은 SpeakerBeam 200/200, 비교 방법 199/200이었다. 이는 등록 화자가 없을 때에도 잔여 음성이 출력되는 양상을 보여주지만, 독립적으로 보정된 화자 존재 확률이나 최적 검출 임계값을 제공하지는 않는다. 존재 조건과 부재 조건을 함께 사용한 검출 성능 평가는 별도의 고정된 의사결정 규칙이 필요하다.</p>')
        if offline_stats:
            b.append(offline_fig('tse_corrected_intervals'))
            sub=readcsv(offline/'statistics/tse_corrected_subgroups.csv')
            b.append(table(['방법','혼합 화자 수','조건 수','조건 평균 WER (%)','단어 수 가중 WER (%)'],[
                ['SpeakerBeam' if r['method']=='speakerbeam' else '분리 + 등록음 선택',int(float(r['value'])),int(r['n']),number(r['mean_wer']*100),number(r['pooled_wer']*100)] for r in sub if r['factor']=='K']))
            b.append('<p>조건별 평균 WER는 각 조건에 같은 가중치를 주고, 단어 수 가중 WER는 전체 오류 수를 전체 정답 단어 수로 나눈다. 두 집계는 서로 다른 질문에 답하므로 같은 수치로 혼용하지 않는다. 세부 차이의 신뢰구간은 대부분 0을 포함한다. 일부 하위 조건의 구간만으로 일반적인 우열을 주장할 수 없으며, 다중 비교 보정이 없는 사후 탐색 분석이다.</p>')
            b.append(offline_fig('tse_absence_scores'))
            absent=readcsv(offline/'statistics/tse_absence_discrimination.csv')
            b.append(table(['방법','대상 존재 / 부재 조건 수','AUROC','경험적 EER (%)','minDCF'],[
                ['SpeakerBeam' if r['method']=='speakerbeam' else '분리 + 등록음 선택',f"{int(r['present'])} / {int(r['absent'])}",number(r['auroc'],3),number(r['eer']*100),number(r['min_dcf'],3)] for r in absent]))
            b.append('<p>출력 투영 전력만으로 대상 화자의 존재를 구분한 AUROC는 약 0.58~0.60이었다. 0.5는 두 집단을 순위로 구분하지 못하는 수준이며, 1은 완전 분리다. 이 표본에서 출력 에너지만을 이용한 판별력이 제한적이라는 결과이며, 화자 존재 검출기를 학습·보정한 결과는 아니다. EER는 약 42~43%였다. 원 파형의 과도한 진폭을 그대로 사용한 초기 부재 판정과 구분한다.</p>')
    else:b.append('<p class="pending">같은 저장 파형을 사용한 진폭 보정 후 ASR 재평가가 예정되어 있다. 추출 모델의 원 출력이나 화자 조합을 바꾸지 않으며, 완료되면 이 절의 표를 갱신한다.</p>')
    b.append('<p>ASR 비교에는 두 방법 모두 동일한 최대 진폭 맞춤을 적용한다. 대상 부재 분석에는 최대 진폭 정규화가 작은 잔여 신호를 인위적으로 키울 수 있으므로 이를 검출 기준으로 사용하지 않는다. 대신 정답 대상 음성을 참조하지 않고 혼합 신호를 추출 파형에 최소제곱 투영한 전력과 VAD 결과를 별도로 보고한다. −40/−30/−20/−10 dB의 고정 기준을 모두 공개하며, 이 사후 민감도 분석을 보정된 대상 부재 검출기의 성능으로 주장하지 않는다.</p>');end()
    section('spatial','5. 공간 정보: 음성 분리, 방향 추정, 다화자 추적')
    b.append('<h3>5.1 LibriCSS의 공식 전사 평가</h3><p>제공된 공식 구간과 정답 전사, 텍스트 정규화 규칙, SCTK/asclite를 사용했다. 공식 test 644구간에 원음 단일 채널, 단일 채널 연속 음성 분리(CSS), 다중 채널 마스크와 MVDR를 각각 적용했다. 개발용 전체 녹음의 보조 점수와 이 공식 구간 점수를 합치지 않았다.</p>')
    b.append(fig('01_libricss'))
    b.append(f'<p>전체 정답 단어 수로 가중한 WER는 원음 {raw:.2f}%, 단일 채널 분리 {value("LibriCSS test","css_mono","WER (%)"):.2f}%, 다중 채널 처리 {mc:.2f}%였다. 원음 대비 다중 채널 처리의 절대 감소는 {raw-mc:.2f} 퍼센트포인트, 상대 감소는 {100*(raw-mc)/raw:.1f}%다. 이는 동일 평가 입력에 대한 처리 방법의 결과이며, 겹침 조건에 따른 차이와 방법별 모델 용량을 함께 해석해야 한다.</p>')
    b.append('<h3>5.2 16채널 녹음이 제공하는 정보</h3><p>UMA-16의 16개 PCM 채널은 각각 독립된 관측 파형이며 특정 화자나 방향을 나타내는 열이 아니다. 같은 시간축과 같은 단시간 푸리에 변환(STFT)을 적용한 뒤 채널 간 위상차(IPD), 레벨차(ILD), 일반화 상호상관(GCC-PHAT), 공간 공분산을 계산한다. 방향 추정(DoA)은 이 관측과 알려진 센서 좌표를 이용해 얻는 추정값이다. 채널을 독립적으로 시간 이동하거나 재표본화하면 공간 정보가 훼손될 수 있다.</p>')
    b.append(table(['관측·특징','계산과 배열 크기','물리적 의미'],[
        ['일반 공간 특징의 STFT','16 kHz, Hann 512샘플(32 ms), 이동 160샘플(10 ms), 앞뒤 0 채움 없음. 1초 16채널이면 97 × 257 × 16 복소 배열','시간 × 주파수 × 마이크. 마지막 축은 화자가 아니라 PCM 채널'],
        ['IPD','arg(X₀ · Xₘ*)의 cos와 sin, 기준 채널 대비 15쌍','위상은 2π 주기이고 주파수별로 다르다. IPD 값 하나가 곧 방위각은 아님'],
        ['ILD','20 log₁₀((|X₀|+ε)/(|Xₘ|+ε)), 15쌍','주파수별 수신 레벨비. 소스 음량·거리·방·센서 특성이 함께 반영됨'],
        ['특징 연결','16개 로그 크기 + IPD cos 15개 + sin 15개 = 46차원. ILD 추가 시 61차원','97 × 257 × 46 또는 61. 각 차원은 고정된 채널·쌍과 특징의 종류에 대응'],
        ['공간 공분산','주파수별 평균 X · Xᴴ, 257 × 16 × 16 복소 행렬','채널 간 복소 상관. 특정 화자 공분산을 얻으려면 해당 화자의 구간·마스크 등이 추가로 필요'],
        ['추가 추적 실험의 SRP 설정','별도 1,024샘플 분석 창, 100 ms 간격, 200–3,500 Hz, 2° 방위각 격자, 상관 4배 보간','일반 특징 추출의 10 ms 간격과 다름. 기하 가정에 맞는 채널 쌍 시간차를 합산']]))
    b.append('<h3>5.3 측정 전달응답 기반 공간 분리</h3><p>순차 재생으로 얻은 전달응답에 알려진 clean 음원을 적용해 통제 혼합을 만들었다. 이 응답에는 방뿐 아니라 스피커와 마이크·재생 및 녹음 경로의 특성이 포함된다. 비교 방법은 기준 단일 마이크, 지연합 빔포밍(delay-and-sum, DS), 최소 분산 무왜곡 응답 빔포밍(MVDR), 단일 채널 신경망 분리, 다중 채널 신경망 마스크, 신경망 마스크와 MVDR의 결합이다. DS는 방향별 시간차를 보정해 합산하고, MVDR는 대상 응답을 유지하면서 출력 간섭 분산을 줄이는 가중치를 구한다.</p>')
    b.append(fig('05_spatial'));b.append(fig('06_ablation'))
    spatialrows=[]
    for m,v in [('S0_reference_mic','1ch'),('S3_sc_css','1ch'),('S4_mc_mask','7ch'),('S5_mc_mvdr','7ch'),('delay_sum','16ch'),('oracle_mvdr','16ch')]:
        rr=[r for r in data['spatial'] if r['method']==m and r['variant']==v]
        defined=[r for r in rr if r.get('si_sdri') is not None]
        label={'S0_reference_mic':'기준 단일 마이크','S3_sc_css':'단일 채널 신경망 분리','S4_mc_mask':'다중 채널 신경망 마스크','S5_mc_mvdr':'신경망 마스크 + MVDR','delay_sum':'DS (정답 응답)','oracle_mvdr':'MVDR (정답 응답·공분산)'}[m]
        qualities=[r['quality'] for r in rr if isinstance(r.get('quality'),dict)]
        spatialrows.append([label,v,len(rr),len(defined),number(mean(rr,'si_sdri')),number(100*np.mean([r['target_wer']['wer'] for r in rr if r.get('target_wer',{}).get('wer') is not None])),number(mean(qualities,'stoi'),3),number(mean(qualities,'pesq'),3)])
    b.append(table(['방법','채널 조건','전체 수','SI-SDRi 유효 수','SI-SDRi (dB)','대상 WER (%)','STOI','PESQ'],spatialrows))
    b.append('<p>파형 점수의 참조는 무잔향 원음이 아니라 측정 전달응답을 거친 대상의 기준 마이크 영상(reference-microphone image)이다. 현재 표에서 신경망 마스크+MVDR는 대상 WER를 기준 마이크의 84.18%에서 37.68%로 낮췄지만, 평균 SI-SDRi는 −6.06 dB였다. 전사 오류 감소와 파형 충실도 개선은 같은 결론이 아니다. 분석적 oracle MVDR도 평균 SI-SDRi −12.18 dB로, 현재 구현·전달응답·평가 참조의 조합에서 이득을 얻지 못했다. “정답 정보를 제공한 MVDR”라는 이름만으로 높은 품질이나 이론적인 최적 성능을 달성했다고 해석하지 않는다.</p>')
    b.append('<p>이 비교에는 정답 정보를 사용하는 부분이 있다. 분석적 DS/MVDR는 측정 대상 응답을 사용하고, oracle MVDR에는 정답 간섭 공분산이 제공된다. 신경망 분리의 파형 평가에서는 정답 대상과 가장 가까운 출력 스트림을 고른다. 따라서 이 결과는 분리 가능한 파형의 품질을 비교하는 데 유용하지만, 정답 없이 대상을 선택하는 전체 시스템의 성능과 동일하지 않다.</p>')
    b.append('<p>단일 채널 복제, 위상 교란, 크기만 유지, 전달응답 대응 오류는 단순히 입력 채널 수를 늘리는 것과 일관된 공간 관계를 제공하는 것의 차이를 조사한다. 신경망 체크포인트는 7채널 입력을 지원하며 분석적 비교의 16채널과 조건이 다르다. 모든 개선을 “마이크 수의 효과”로 귀속시키지 않는다. SI-SDR 평균에서 제외된 무음 출력도 원표에 남아 있으므로, 정의 가능한 사례의 평균만으로 실패 빈도를 숨기지 않아야 한다.</p>')
    b.append(fig('13_temporal'))
    b.append('<p>시간축 합성의 결과는 화자 수를 늘렸을 때 군집화가 어떻게 달라지는지 살펴보는 보조 실험이다. 이 단계의 DER 분모는 설계된 재생 시간이다. 원 발화의 내부 쉼에도 재생 구간 참조가 유지되므로 음성 누락 항이 크게 나타날 수 있다. 따라서 공개 회의의 사람 주석 기반 DER와 절대값을 직접 비교하거나, 실제 방에서 10명이 말할 때의 오류율로 해석하지 않는다.</p>')
    b.append('<h3>5.4 공개 실측 자료의 이동 음원 방향 추정</h3><p>RealMAN의 공개 센서 좌표와 음원 위치 주석을 이용해 9채널과 32채널 SRP-PHAT를 비교했다. SRP-PHAT는 후보 방향의 예상 시간차에 맞춰 채널 쌍의 위상 정규화 상호상관을 합산하는 방향 추정 방법이다. 프레임별 추정과 과거 관측만 사용하는 시간 추적을 구분했다. 전체 689개 녹음은 개발용 두 방과 평가용 두 방에서 정지·이동 음원을 포함하도록 고정 선택했다.</p>');b.append(fig('07_realman'))
    b.append('<p>추적은 잡음성 각도 변동을 줄일 수 있지만 움직임에 대한 지연을 유발할 수도 있다. 평균 오차 하나로 이를 구분하지 않고 정지와 이동을 나누어 평가한다. 이 결과는 실제 음원 위치 정답을 사용한 증거이지만, 한 음원을 추적하는 과제이므로 여러 화자의 위치 교차와 전역 화자 ID 유지까지 검증하지는 않는다.</p>')
    b.append('<h3>5.5 다화자 위치 이동과 교차</h3><p>추가 합성에서는 P와 Q를 비교한다. P는 다중 채널 음성 분리→음색 임베딩→군집화 순서이고, Q는 방향 후보 추적→방향을 따른 음성 추출→음색 임베딩 연결→전역 화자 ID 순서다. Q7과 Q16을 분리해 7채널 비교와 배열 크기 비교를 구분하고, 음색 연결 없이 위치 궤적 ID만 사용하는 대조 조건도 포함한다.</p>')
    tracking=read(root/'tracking/completion.json',{})
    if tracking.get('completed')==585:
        if '15_tracking' in figures:b.append(fig('15_tracking'))
        b.append(image(root/'tracking/fig3_synthetic_angle_similarity.png','각도 차이와 음색 유사도에 따른 P/Q 비교','생성된 명목 배열 좌표, 유사도 5분위 × 각 5개 화자 조합 × 5각도 × 3 SIR. 실제 UMA-16의 실측 각도 그림이 아니다.'))
        records=[read(p) for p in (root/'tracking').glob('*/result.json')]
        groups=[('angle_similarity','static','2음원 정지'),('angle_similarity','moving','2음원 이동'),('angle_similarity','crossing','2음원 교차'),('many_speaker_tracking','moving','다수 화자 이동'),('many_speaker_tracking','crossing','다수 화자 교차')]
        trackingrows=[];knownrows=[]
        for family,motion,label in groups:
            rr=[r for r in records if r['case']['family']==family and r['case']['motion']==motion]
            trackingrows.append([label,len(rr),*[number(100*np.mean([r['conditions'][m]['der'] for r in rr])) for m in ['raw_unknown','P_unknown','Q7_unknown','Q16_unknown']]])
            for m,methodlabel in [('P','분리 후 음색 연결'),('Q7','7채널 방향 후 음색 연결'),('Q16','16채널 방향 후 음색 연결')]:
                unknown=[r['conditions'][m+'_unknown'] for r in rr];known=[r['conditions'][m+'_known'] for r in rr]
                knownrows.append([label,methodlabel,number(mean(unknown,'der',100)),number(mean(known,'der',100)),number(mean(unknown,'speaker_count_error')),number(mean(unknown,'id_switches'))])
        b.append(table(['조건','혼합 수','원음 DER (%)','P DER (%)','Q7 DER (%)','Q16 DER (%)'],trackingrows))
        b.append(table(['조건','방법','화자 수 미제공 DER (%)','정답 화자 수 제공 DER (%)','미제공: 예측 수 − 정답 수','미제공: 평균 ID 전환 수'],knownrows))
        contrasts=read(root/'tracking/paired_ci.json',[]);contrastrows=[]
        for family,motion,label in groups:
            for method in ['Q7_unknown','Q16_unknown']:
                c=next(r for r in contrasts if r['family']==family and r['motion']==motion and r['method']==method)
                contrastrows.append([label,'Q7 − P' if method=='Q7_unknown' else 'Q16 − P',number(c['mean']*100),f"[{c['ci95'][0]*100:.2f}, {c['ci95'][1]*100:.2f}]",c['n_clusters']])
        b.append(table(['조건','비교: 화자 수 미제공','DER 차이 (퍼센트포인트)','군집 부트스트랩 95% 구간','화자 조합 수'],contrastrows))
        b.append('<p>Q16과 P의 차이는 두 음원 이동에서 −5.10 퍼센트포인트(95% 구간 −7.75~−2.54), 다수 화자 이동에서 −5.34(−7.02~−4.04), 다수 화자 교차에서 −5.34(−6.93~−3.76)였다. 두 음원 정지와 교차의 구간은 0을 포함한다. 같은 7채널인 Q7은 이 구현에서 모든 조건군의 P보다 DER가 높았다. 따라서 방향 정보를 먼저 처리하면 항상 좋아진다는 결론은 성립하지 않는다. Q16과 P는 채널 수까지 달라 순서와 센서 수의 효과를 분리할 수 없으며, 다수 화자 비교의 독립 화자 조합은 5개뿐이다.</p>')
        b.append('<p>특히 두 음원 이동의 Q16은 정답 화자 수를 주지 않으면 평균 DER 61.04%, 제공하면 34.63%였다. 미제공 조건에서는 정답보다 평균 11.29개 많은 화자 ID를 만들었다. 방향을 따라 음성을 추출하는 단계만으로 전역 신원 연결이 해결되지 않음을 보여준다. 위치 궤적 ID만 사용한 대조 조건의 DER는 같은 조건에서 87.85%로, “위치 궤적 하나=화자 한 명”으로 간주하는 방법도 충분하지 않았다. 현재의 군집화 임계값을 이 결과에 맞춰 사후 변경하지 않았다.</p>')
        b.append('<p>같은 방향에 있는 음성을 잘 추출하더라도 짧은 구간별 임베딩을 서로 다른 화자로 나누면 전체 화자 ID가 유지되지 않는다. 위 표는 정답 화자 수를 제공했을 때와 추정했을 때의 차이, 화자 수의 과대·과소 추정, ID 전환을 함께 보여준다. 정답 화자 수 제공은 군집 수에 관한 추가 정보이므로 실제 추정 조건의 성능으로 합치지 않는다. 방향 오차는 대응된 검출에만 계산될 수 있어, 원표의 누락을 포함한 위치 재현율 및 화자 ID까지 일치하는 재현율을 함께 봐야 한다.</p>')
        b.append('<p>585개 조건의 계산이 완료됐다. 정지·이동·교차와 다수 화자 조건의 DER, 위치 오차, ID 전환과 궤적 연속성을 <a href="../tracking/metrics.csv">전체 원표</a>와 <a href="../tracking/paired_ci.json">화자 조합별 쌍 비교 신뢰구간</a>에서 확인할 수 있다.</p>')
    else:b.append(f'<p class="pending">전체 585개 조건 중 {len(list((root/"tracking").glob("*/result.json")))}개 조건의 결과가 저장되어 있다. 전체 조건 완료 전 부분 평균을 최종 비교 결과로 제시하지 않는다.</p>')
    b.append('<p>추가 거리 실험은 0.3/1/2 m, 10개 방위각, 두 합성 방, 정지/이동, 5개 clean 화자를 교차한 600조건이다. 평면파와 구면파 가정의 SRP-PHAT를 비교한다. 구면파 거리 후보는 사전에 고정한 격자이며 정확한 연속 거리 추정기로 검증된 것은 아니다. 반사는 직접 경로와 1차 반사로 단순화했다.</p>')
    b.append('<p>방 크기는 6 × 5 × 2.7 m와 8 × 6 × 3.3 m, 반사 경로 진폭 계수는 각각 0.35와 0.65로 설정했다. 실제 잔향 시간(RT60)을 측정해 맞춘 방 모델은 아니다. 정지 또는 20초 동안 90° 이동하는 궤적을 만들고, 앞의 2초는 잡음만 포함했다. 기준 채널에서 발화 구간 신호 대 잡음비를 20 dB로 고정한 뒤 전체 진폭을 조정했으므로 거리 증가에 따른 실제 현장의 수신 SNR 감소를 그대로 재현한 비교가 아니다. 센서 간 시간차와 근거리 파면 곡률에 대한 민감도를 주로 살펴본다.</p>')
    if read(root/'geometry_simulation/completion.json',{}).get('completed')==600:
        if '16_geometry' in figures:b.append(fig('16_geometry'))
        b.append(image(root/'geometry_simulation/simulation_direction_confusion.png','거리별 합성 방향 혼동 행렬','생성 좌표 기준 결과. 사용자의 실제 장비 배치를 변경하거나 실측한 결과가 아니다.'))
        records=[read(p) for p in (root/'geometry_simulation').glob('*/result.json')];geometryrows=[]
        for motion,label in [('static','정지'),('moving','이동')]:
            for distance in [.3,1.,2.]:
                rr=[r for r in records if r['case']['motion']==motion and r['case']['distance']==distance]
                for method,methodlabel in [('plane_wave_framewise','평면파·프레임별'),('spherical_wave_framewise','구면파·프레임별'),('plane_wave_causal','평면파·시간 추적'),('spherical_wave_causal','구면파·시간 추적')]:
                    metrics=[r['conditions'][method] for r in rr]
                    geometryrows.append([label,distance,methodlabel,len(rr),number(mean(metrics,'mae')),number(mean(metrics,'recall10',100)),number(mean(metrics,'recall20',100))])
        b.append(table(['음원','거리 (m)','방법','조건 수','MAE (°)','10° 이내 (%)','20° 이내 (%)'],geometryrows))
        b.append('<p>평면파·프레임별 추정의 MAE는 정지 조건에서 거리 0.3/1/2 m 순으로 2.45°/2.50°/2.67°, 이동 조건에서는 2.80°/2.87°/3.05°였다. 구면파 모델로 바꾼 평균 차이는 각 조건군에서 0.1°보다 작아 이 합성 설정에서 큰 개선을 확인하지 못했다. 이 값은 여러 2° 격자 추정의 오차를 평균한 차이이며 개별 프레임을 0.1° 정밀도로 추정했다는 뜻이 아니다. 현재 시간 추적 설정도 모든 거리·움직임 조건군에서 평균 MAE를 소폭 높였다. 평활화 자체를 정확도 개선과 동일시하지 않는다.</p>')
        b.append('<p>표는 음원·방·각도 조건별 점수를 동일 가중한 평균이다. 정지와 이동에서 시간 추적의 이득이 다를 수 있으므로 함께 평균해 효과를 단정하지 않는다. 합성 시 사용한 음속·센서 좌표와 추정 시 사용하는 좌표가 일치하고 구면파 격자에 생성 거리가 포함되어, 실제 현장의 좌표 오차와 배열 보정 오차에 비해 유리한 조건이다. 실제 방에서의 성능은 별도의 좌표 측정과 검증된 음원 녹음 없이는 확인할 수 없다.</p>')
    end()
    section('language','6. 언어 정보: 화자 교정, 오류 탐지, 오디오 언어 모델')
    b.append('<h3>6.1 텍스트 문맥만으로 화자 ID를 교정할 수 있는가?</h3><p>먼저 음향 처리로 만든 ASR 전사·시간·화자 ID를 고정했다. 텍스트 모델은 선택된 발화의 화자 ID만 바꿀 수 있으며 단어나 시간은 바꿀 수 없다. 문맥 없음, 현재 발화, 앞뒤 2발화, 앞뒤 5발화, 교란 문맥, 무관 문맥, 정답 문맥을 비교했다. 신뢰도 제공 여부도 나눴으나 이 점수들이 실제 정확도 확률로 보정되어 있다는 뜻은 아니다.</p>')
    b.append(fig('08_text_context'));textrows=[]
    for c in ['none','current','neighbors2','neighbors5','shuffled','unrelated','oracle']:
        rr=[r for r in data['text_correction'] if r['context']==c and r['confidence'] is True]
        delta=[100*(r['wder_after']-r['wder_before']) for r in rr if r['wder_after'] is not None and r['wder_before'] is not None]
        label={'none':'문맥 없음','current':'현재 발화','neighbors2':'앞뒤 2발화','neighbors5':'앞뒤 5발화','shuffled':'내용을 섞은 문맥','unrelated':'무관한 문맥','oracle':'정답 문맥'}[c]
        textrows.append([label,len(rr),number(np.mean(delta)),int(sum(r['corrected_words'] for r in rr)),int(sum(r['damaged_words'] for r in rr)),number(mean(rr,'matching_coverage',100))])
    b.append(table(['문맥·신뢰도 제공 조건','회의 수','WDER 변화 (pp)','올바르게 고친 단어','새로 잘못 할당한 단어','ASR 단어 매칭률 (%)'],textrows))
    b.append('<p>문맥을 제공하지 않거나 사용 가능한 단서가 부족할 때는 수정하지 않는 응답이 많았다. 이는 오류가 사라졌다는 뜻이 아니라 기존 결과가 유지되었다는 뜻이다. 반대로 문맥을 넓혀 수정이 늘더라도 이미 올바른 단어의 화자 할당을 손상시킬 수 있다. 교정 전후 WDER, 수정 정밀도와 손상률을 함께 읽어야 한다. 정답 문맥은 실제 배포에서 사용할 수 없는 비교 조건이다.</p>')
    b.append('<h3>6.2 오류를 알아차리는 것과 발화를 복구하는 것은 다르다</h3><p>누락 발화, 화자 교환, 화자 병합, 화자 분할, ASR 단어 오류, 허위 삽입을 정답 전사에 의도적으로 넣었다. 오류 없는 전사도 포함해 오검출을 측정했다. 모델이 오류 종류를 맞히는 것, 잘못된 시간 구간을 찾는 것, 올바른 화자 ID를 제안하는 것, 실제 발화 내용을 복구하는 것은 서로 다른 과제다.</p>');b.append(fig('09_error_detection'))
    controlled=[]
    for c,label in [('none','문맥 없음'),('correct','관련 문맥'),('shuffled','내용을 섞은 문맥'),('unrelated','무관한 문맥')]:
        positive=[r for r in data['controlled_error_detection'] if r['context']==c and r['error']!='no_error']
        negative=[r for r in data['controlled_error_detection'] if r['context']==c and r['error']=='no_error']
        nv=[r for r in negative if r['negative_control_false_positive'] is not None]
        controlled.append([label,f"{sum(r['localized_detection'] is True for r in positive)}/{len(positive)}",
            sum(r['localized_detection'] is None for r in positive),f"{sum(r['negative_control_false_positive'] is True for r in nv)}/{len(nv)}",len(negative)-len(nv)])
    b.append(table(['문맥','위치 검출 성공 / 오류 주입 요청','오류 주입 중 무효 응답','거짓양성 / 유효한 무오류 응답','무오류 조건 중 무효 응답'],controlled))
    actual=[]
    for c in ['none','correct','shuffled','unrelated']:
        rr=[r for r in data['real_error_detection'] if r['context']==c]
        tp=sum(r['localized_true_positives'] for r in rr);fp=sum(r['false_positives'] for r in rr);events=sum(r['reference_events'] for r in rr)
        label={'none':'문맥 없음','correct':'관련 문맥','shuffled':'내용을 섞은 문맥','unrelated':'무관한 문맥'}[c]
        actual.append([label,len(rr),int(events),int(tp),int(fp),number(100*tp/events if events else None),number(100*tp/(tp+fp) if tp+fp else None)])
    b.append(table(['문맥','실제 오류 평가 응답 수','참조 오류 사건','위치 일치 참양성','거짓양성','재현율 (%)','정밀도 (%)'],actual))
    b.append('<p>실제 파이프라인 오류 평가는 별도로 48개 구간 × 4문맥에 대해 수행했다. 참조 오류는 정답과 ASR의 정렬을 이용한 누락·화자 할당 오류의 계산상 정의이며 사람이 청취해 판정한 모든 오류와 동일하지 않다. 검출이 없으면 정밀도 분모가 0이 될 수 있으므로 이를 0%나 100%로 임의 대체하지 않는다. 음향 재검증을 요청했다는 응답 자체를 복구 성공으로 세지 않는다.</p>')
    b.append('<h3>6.3 원음을 직접 입력한 ALM의 본 비교</h3><p>Qwen2-Audio-7B-Instruct의 고정 버전을 4-bit NF4로 실행했다. 입력은 16 kHz 단일 채널이며 평가 구간은 20초, 모델 입력은 최대 30초로 제한했다. 16개의 채널을 붙여 넣어 배열 구조를 이해한다고 가정하지 않았다. 공간 조건의 효과는 전처리된 단일 음성이나 분리된 출력에서 전달된다.</p>');b.append(fig('10_audio_language'))
    b.append(table(['조건','입력','추가 비용·해석'],[
        ['T0','ASR 전사 → 텍스트 LLM','오디오 직접 접근 없음.'],['T1','원음 단일 채널 → ALM','원음을 통한 음향·언어 정보 접근.'],['T2','원음 + ASR 힌트 → ALM','잘못된 힌트가 출력에 영향을 줄 수 있다.'],['T3','가장 에너지가 큰 공간 처리 출력 → ALM','분리 비용을 포함한다. 정답 음원 선택을 사용하지 않는다.'],['T4','분리 출력 3개를 각각 ALM에 입력','분리와 여러 번의 ALM 호출을 포함한다. 출력 간 중복·화자 ID 불일치도 최종 오류가 된다.']]))
    audits=readcsv(root/'review/audio_schema_correction.csv');schema=[]
    for group in sorted({r['experiment'] for r in audits}):
        rr=[r for r in audits if r['experiment']==group];schema.append([{'audio_language':'NOTSOFAR ALM 본 비교','clean_counterfactual':'정답 원음 대조 실험','wolf_audio':'WOLF ALM'}[group],len(rr),sum(bool(r['corrected_valid_schema']) for r in rr),sum(r['original_valid_schema']!=r['corrected_valid_schema'] for r in rr)])
    b.append('<p><strong>출력 형식 판정의 정정:</strong> 일부 응답은 화자별 전사 목록 대신 성별·화자 수·발화 시간 같은 메타데이터를 생성했다. 초기 형식 검사에서는 전사 목록 키가 없어도 빈 목록으로 간주하는 오류가 있었다. 원 모델 응답과 원 WER/cpWER를 보존한 채, 명시적인 전사 목록이 있는지를 별도 표에서 다시 판정했다.</p>')
    b.append(table(['실험','응답 결과 수','정정 후 형식 적합','형식 판정 변경'],schema))
    b.append('<p>따라서 본 C3 점수는 요구한 출력 형식 아래에서의 전체 처리 결과다. 이를 “ALM이 음성을 들을 수 없다”는 일반적 결론으로 확대하면 안 된다. 이 문제를 구분하기 위해 기존 개발 음원 41개에 공식 예제의 일반 전사 질문과 단일 text 필드 JSON 요청을 각각 적용하는 사후 비교를 추가했다. 원 본 실험을 대체하지 않고, 화자 할당 정확도 대신 출력 내용의 어휘적 정답 지원 정도를 비교한다.</p>')
    diagnostic=read(root/'audio_format_diagnostic/summary.json',[])
    if diagnostic:
        if '17_format' in figures:b.append(fig('17_format'))
        b.append(table(['자료','요청 형식','음원 수','정답 어휘 재현율 평균 (%)','정답에 없는 출력 단어 수'],[[{'notsofar':'NOTSOFAR','wolf':'WOLF','clean_synthetic':'정답 원음 합성'}[r['dataset']],{'primary_strict_turn_schema':'본 실험의 화자별 전사 형식','official_plain':'일반 전사 질문','single_text_json':'단일 전사 필드 JSON'}[r['condition']],r['n'],number(r['mean_lexical_word_recall']*100),r['lexical_extra_words']] for r in diagnostic]))
        b.append('<p>같은 NOTSOFAR 12개 입력에서 정답 어휘 재현율은 본 화자별 형식 7.52%, 일반 전사 질문 78.30%, 단일 전사 필드 JSON 78.43%였다. 정답 원음 합성 15개에서도 0%에서 각각 40.66%, 39.19%로 달라졌다. 음원과 모델을 바꾸지 않고 요청 형식을 바꿨을 때 출력 내용이 크게 달라져, 본 C3 실패에 출력 지시의 영향이 포함되어 있음을 확인했다. 그러나 이 사후 비교는 단어 순서·화자·시간을 평가하지 않으므로 78% 화자별 전사 정확도를 달성했다는 뜻이 아니다. 새 요청 형식을 미사용 평가 자료에서 검증한 결과도 아니다.</p>')
    else:b.append('<p class="pending">출력 형식 비교 82응답은 순차 실행 목록에 포함되어 있다. 결과가 모두 저장되면 이 절에 표를 추가한다.</p>')
    b.append('<h3>6.4 잘못된 텍스트 힌트를 따르는가?</h3><p>정답 단어 일부를 음성에 없는 단어로 바꾼 힌트를 제공하고, 모델이 이를 그대로 복사하는지 확인했다. 5개 clean 화자 조합과 SIR −5/0/+5 dB의 15개 혼합에서 분리된 각 원음, 혼합 음성, 올바른 힌트와 잘못된 힌트를 비교했다. 원음의 완전한 전사가 알려져 있으므로 잘못 삽입한 단어가 실제 원음에 없다는 점은 확인할 수 있다.</p>')
    b.append('<p>다만 어휘가 정답에 포함된다는 사실만으로 모델이 실제 음향 근거를 사용했다고 증명할 수는 없다. 현재 자료의 “정답에 의해 지원되는 단어”, “정답에 없는 단어”, “누락 단어”, “잘못된 화자에 할당된 단어”는 어휘 정렬 또는 단어 다중집합 기반의 대리 지표다. 독립 청취 판정을 한 것처럼 이름을 붙이지 않았다. 원음별 ASR 비교와 원 모델 응답, 선택적 청취 검토 양식을 함께 보존한다.</p>');end()
    section('fusion','7. 정보 결합: 평균 성능, 발화 복구, 화자별 오류, 처리 비용')
    b.append('<p>같은 48개 20초 구간에 None, A, S, L, A+S, A+L, S+L, A+S+L의 8조건을 적용했다. None은 Whisper 단일 채널 ASR와 하나의 익명 화자이고, A는 ECAPA/AHC를 통한 화자 연결, S는 추정 마스크와 MVDR를 이용한 3개 출력, L은 Qwen2.5-3B의 화자 ID 교정이다. L은 단어와 시간을 바꾸지 않는다. 모든 조건에서 공통 ASR의 학습된 언어 지식은 유지된다.</p>');b.append(fig('11_fusion'))
    rows=[]
    for c in ['None','A','S','L','A+S','A+L','S+L','A+S+L']:
        rr=[r for r in data['fusion'] if r['condition']==c]
        rows.append([c,len(rr),number(mean(rr,'cpwer',100)),number(mean(rr,'tcpwer',100)),number(mean(rr,'conditional_recovery',100)),number(mean(rr,'damage_rate',100)),number(mean(rr,'seconds'))])
    b.append(table(['조건','구간 수','cpWER (%)','tcpWER (%)','기존 오류의 조건부 복구율 (%)','기존 정답의 손상률 (%)','평균 처리 시간 (초)'],rows))
    keyed={(r['case'],r['condition']):r for r in data['fusion']};deltas=[]
    for r in data['fusion']:
        if r['condition']=='A+S+L':deltas.append(dict(cluster=r['meeting'],delta=r['cpwer']-keyed[(r['case'],'A+S')]['cpwer']))
    difference=paired_cluster_ci(deltas,'delta','cluster');ci=difference['ci95']
    b.append(f'<p>A+S에 L을 더했을 때 회의별 평균 cpWER 차이(A+S+L − A+S)는 {difference["mean"]*100:+.2f} 퍼센트포인트였고, 회의 단위 95% 부트스트랩 구간은 [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] 퍼센트포인트였다. 이는 완료된 개발 표본에 대한 추가 쌍 비교이며, 다중 비교를 보정한 확증적 검정은 아니다. 이 구현에서는 언어 교정을 모든 구간에 추가하는 전략의 이점을 확인하지 못했다.</p>')
    b.append('<p>복구 성공은 최적 화자 대응 아래에서 발화 WER≤0.2와 시간 IoU≥0.5를 함께 만족해야 한다. 기존 결과에서 누락된 내용을 복원했는지, 화자만 바로잡았는지, 이미 올바른 결과를 손상했는지를 구분한다. 정답을 보고 가장 좋은 방법을 고르는 oracle 선택은 가능한 이득의 상한을 보여줄 뿐, 실제로 그 방법을 선택하는 시스템을 구현했다는 뜻이 아니다.</p>');b.append(fig('12_worst_speaker'))
    b.append('<p>화자별 오류와 비용은 평균 cpWER와 함께 해석해야 한다. 평균이 개선되더라도 특정 화자의 발화가 계속 빠질 수 있고, 개선이 적은데 여러 번의 모델 호출이 필요할 수 있다. 따라서 앞으로의 선택 정책은 평균 정확도뿐 아니라 누락 복구, 기존 정답 손상, 처리 시간과 화자별 최악 오류를 함께 최적화해야 한다. 현재 결과로 학습된 정책을 평가했다고 주장하지 않는다.</p>');end()
    section('wolf','8. WOLF 추가 실험과 정답 주석의 한계')
    b.append('<p>로컬 WOLF 녹음 14개에서 결과를 보기 전에 중앙 120초 구간을 고정 선택했다. 개별 헤드셋을 독립적으로 자동 전사해 참조 후보를 만들었고, 배열의 7개 채널을 사용하는 음향·텍스트·오디오 언어 모델을 순차 실행했다. 8채널 원본 자료는 보존했다. 전체 자료의 공식 벤치마크를 재현한 범위는 아니다.</p>')
    b.append(table(['항목','완료된 실행 범위','현재 해석'],[
        ['음향 처리','14개 녹음, 화자 수 제공/미제공 및 ASR','헤드셋 자동 전사와 비교한 잠정 지표'],
        ['텍스트 교정','14 × 7문맥 × 신뢰도 2조건 = 196조건; 모델 응답 2,352건','전사·시간을 고정한 화자 ID 교정'],
        ['통제 오류 탐지','140개 응답','자동 전사를 바탕으로 만든 오류 조건의 탐색 분석'],
        ['ALM 비교','14 × 4구간 × 7조건 = 392개 응답 결과','본 출력 형식의 실패를 포함하며 정답 유효성도 미확인']]))
    b.append('<p>사용자는 별도의 사람이 확인한 화자별 전사·시간 주석이 없다고 확인했다. 개별 헤드셋에는 다른 화자의 누설이 있을 수 있고, 자동 전사에는 누락·중복·잘못된 단어가 있을 수 있다. 따라서 WOLF 점수를 사람 정답 기준의 WER/DER 또는 공식 성능으로 발표할 수 없다. 정답 후보의 오류와 평가 대상 모델의 오류가 혼합되어 있기 때문이다.</p>')
    wolfidentity=[]
    for duration in [.5,1,2,4,8]:
        row=[duration]
        for k in [1,2,3]:
            rr=[r for r in data['wolf_identity'] if r['N']==10 and r['duration']==duration and r['K']==k and (k==1 or (r['SIR']==0 and r['imposed_overlap']==.4))]
            row.extend([number(mean(rr,'eer',100)),number(mean(rr,'top1_accuracy',100))])
        wolfidentity.append(row)
    b.append(table(['질의 길이 (초)','K=1 EER (%)','K=1 식별률 (%)','K=2 EER (%)','K=2 식별률 (%)','K=3 EER (%)','K=3 식별률 (%)'],wolfidentity))
    b.append('<p>위 표는 초기 WOLF 헤드셋 식별 실험 중 후보 N=10 조건이다. K=2/3은 SIR=0 dB와 재생 구간 겹침 40%를 고정했고 유사도 분위별 지표를 동일 가중했다. 헤드셋별 파일 대응을 참조로 삼은 식별 비교이므로 실제 배열에서 10명의 발화를 올바르게 분할했다는 결과가 아니며, 누설 음성이 임베딩에 미친 영향을 배제할 수 없다.</p>')
    b.append('<p>현재 WOLF 결과는 실제 입력, 원 응답, 조건별 처리 비용, 출력 형식 실패와 잠정 점수의 분포를 조사하는 데 사용할 수 있다. 그러나 후보 점수가 개선되었다는 사실만으로 사람의 발화를 더 정확하게 복원했다고 결론 내리지 않는다. <a href="wolf_text_provisional.csv">텍스트 잠정 지표</a>와 <a href="wolf_audio_provisional.csv">ALM 잠정 지표</a>의 참조 상태를 유지한다.</p>')
    if '18_wolf' in figures:b.append(fig('18_wolf'))
    wolftext=readcsv(out/'wolf_text_provisional.csv');wolfrows=[]
    for context,label in [('none','문맥 없음'),('current','현재 발화'),('neighbors2','앞뒤 2발화'),('neighbors5','앞뒤 5발화'),('shuffled','순서 교란'),('unrelated','무관 문맥'),('oracle','자동 참조 문맥')]:
        for confidence in [False,True]:
            rr=[r for r in wolftext if r['context']==context and r['confidence']==confidence]
            wolfrows.append([label,'제공' if confidence else '미제공',len(rr),number(mean(rr,'wder_before',100)),number(mean(rr,'wder_after',100)),number(mean(rr,'damage_rate',100))])
    b.append(table(['문맥','신뢰도','녹음 수','자동 참조 WDER: 교정 전 (%)','교정 후 (%)','참조상 기존 정답 손상률 (%)'],wolfrows))
    b.append('<p>위 WDER는 자동 참조와 매칭된 단어만의 화자 할당 지표다. 대부분의 문맥 조건에서 화자 할당을 바꾸지 않는 출력이 많으므로 손상률 0%만으로 유용한 교정기라고 판단할 수 없다. 미검증 참조를 입력한 조건도 사람의 정답을 제공한 상한 실험으로 해석하지 않는다.</p>');end()
    section('physical','9. 현재 UMA-16 배치에서의 실측')
    if offline_complete:b.append('<p><strong>현재 상태:</strong> 새 재생·녹음은 사용자 요청으로 중단되어 있다. 이 절의 녹음과 재생 검사는 모두 중단 이전에 수행한 기록이다. 이번 추가 작업은 저장된 파일만 읽어 분석했으며 장치에 접근하지 않았다.</p>')
    b.append('<p>사용자가 제공한 배치는 배열 앞쪽의 발표자 위치 2개와 뒤쪽 불규칙 두 줄의 8개 음원이다. 처음부터 같은 배치였으며 도식 번호와 실제 USB 장치 번호는 일치하지 않는다고 확인했다. 현재 배치를 바꾸지 않기를 원한다는 조건을 반영했다. 도식의 픽셀 거리나 번호를 실제 각도·거리·채널 정답으로 변환하지 않았다.</p>')
    b.append(image(prior.parents[1]/'data/physical_setup/20261116_user_layout/20261116_layout.png','사용자가 제공한 현재 배치의 개략도','발표자 위치 2개와 뒤쪽의 불규칙한 두 줄. 정확한 각도·거리·높이 자료가 아니며 번호는 USB 장치 번호와 다르다.'))
    gate=read(root/'empirical_output_gate/result.json',{})
    if gate:b.append(f'<p>초기 직접 응답 템플릿을 이용한 순차·동시 출력 검증의 결과: 전체 10개 중 {gate.get("accepted",0)}개가 해당 검출·시간 안정성 조건을 만족했다. 전체 통과 여부: <strong>{"통과" if gate.get("all_ten_outputs_verified") else "미통과"}</strong>. 이는 식별 신호 도착에 대한 결과이며, 그 자체가 실제 다화자 음성 실험 완료를 의미하지 않는다.</p>')
    else:b.append('<p class="pending">기록된 응답을 직접 참조하는 새 순차·동시 재생 검증을 대기 중이다. 기존 검증에서는 10개 출력의 동시 도착을 모두 입증하지 못했다. 새 결과가 없는 상태에서 성공으로 대체하지 않는다.</p>')
    b.append('<p>새 검증은 첫 순차 재생에서 얻은 응답을 이용하고 이후 반복과 10개 동시 출력을 별도로 판정한다. 위상을 무작위화한 대조 신호의 상관 최대값으로 검출 기준을 정하고 마지막 반복의 도착 시간으로 안정성을 확인한다. 이는 유한한 음향 대조 실험이며 모집단에 대해 보정된 오경보 확률을 의미하지 않는다. 모든 재생 볼륨 설정은 원래 값으로 복원한다.</p>')
    if '19_playback' in figures:b.append(fig('19_playback'))
    if gate:
        b.append(table(['USB 열거 번호','순차 최소 상관','순차 검출 기준','동시 최소 상관','동시 검출 기준','종합 판정'],[[r['device_index'],number(min(r['sequential']['normalized_multichannel_correlation']),4),number(r['sequential']['threshold'],4),number(min(r['simultaneous']['normalized_multichannel_correlation']),4),number(r['simultaneous']['threshold'],4),'통과' if r['accepted'] else '미통과'] for r in gate['rows']]))
        b.append('<p>이 결과는 지정된 신호·볼륨·배치·검출 방법에서 출력의 도착을 입증했는지에 관한 결과다. 검출 실패만으로 스피커 고장, USB 전송 실패 또는 특정 음향 원인을 구별할 수 없다. 재생 프로그램의 정상 종료와 16채널 PCM의 유효성도 음원의 도착을 대신 입증하지 않는다. 기준을 사후에 완화해 통과로 바꾸지 않았다.</p>')
    if (root/'fixed_layout_features/measured_channel_relations.png').exists():b.append(image(root/'fixed_layout_features/measured_channel_relations.png','현재 배치에서 수집한 PCM 채널의 관계','? 표시는 해당 순차 재생에서 음원 도착이 확인되지 않았다는 뜻이다. 해당 행은 배경 소음 등을 포함한 녹음의 통계이며 스피커별 공간 응답이 검증됐다는 의미가 아니다. 채널 레벨은 dBFS로 보정된 음압 dB SPL과 다르며, 좌표 정답이 없어 절대 방향 오차를 계산하지 않았다.'))
    followup=root.parent/'fixed_layout_followup_20261116'
    later=read(followup/'gate_level020/result.json',{})
    if later and offline_stats:
        b.append('<h3>9.1 중단 이전 추가 측정과 저장 파일 분석</h3><p>앞선 실패 원인을 구분하기 위해 3개 출력을 ALSA와 PipeWire 경로에서 각각 측정한 6건의 진단을 보존했다. 주파수 스윕 신호의 도착이 관측되어 모든 출력 장치가 고장 났다고 판단할 근거는 없었다. 이후 최대 디지털 진폭을 0.06에서 0.20으로 높인 잡음 식별 신호로 10개 출력을 재측정했고, 동일한 검출·시간 안정성 기준에서 2개가 통과했다. 재생 PCM 볼륨은 25%였으며 원래 설정으로 복구했다. 이는 중단 전에 완료된 재측정이다.</p>')
        b.append(table(['측정 기록','완료 상태','통과 출력 수','이번 작업'],[
            ['최대 진폭 0.06 잡음 코드','측정·판정 완료','0/10','기존 기록 보존'],
            ['최대 진폭 0.20 잡음 코드','측정·판정 완료',f"{later['accepted']}/10",'저장된 10건의 순차 녹음에서 공간 특징 계산'],
            ['위상 부호화 스윕 코드','사용자 요청으로 중단','전체 판정 없음','재개하지 않음; 남아 있는 파일과 중단 기록 보존']]))
        b.append(image(offline/'saved_recording_features/measured_channel_relations.png','중단 이전 추가 녹음의 채널 관계','최대 진폭 0.20 잡음 코드의 기존 녹음만 분석했다. USB 열거 번호는 도식 번호와 다르다. ? 행은 순차 음원 검출이 확인되지 않아 음원별 물리 응답으로 해석할 수 없다. 이번 계산은 새 재생·녹음을 포함하지 않는다.'))
        b.append('<p>2/10이라는 결과도 10개 출력 전체의 동시 도착을 검증한 것은 아니다. 실제 음성 285조건은 실행되지 않았다. 사용자의 중단 지시 이후 재생·녹음 프로세스를 종료하고 출력 설정 20개와 마이크 설정 4개를 저장값으로 복구했다. 실제 음원 좌표가 없어 이 추가 분석에서도 실측 DoA 오차를 산출하지 않는다.</p>')
    speech=read(root/'physical_speech/completion.json',{})
    b.append(table(['항목','상태·근거'],[
        ['정확한 음원 좌표','제공되지 않음. 대략적인 도식만 있음.'],['PCM 채널과 물리적 마이크 대응','명목 제조사 배치와 실제 장치 대응의 독립 검증을 구분함.'],
        ['0.3/1/2 m 거리·방 변경·실제 이동','배치 유지 조건에 따라 실행하지 않음. 공개 실측과 명시적인 합성으로 보완.'],
        ['실측 DoA 혼동 행렬','각도 정답이 없어 작성하지 않음. 합성 혼동 행렬을 이 결과로 대체하지 않음.'],
        ['실제 음성 재생',{'blocked_failed_probe_gate':'식별 신호 검증 미통과로 실행하지 않음. 계획한 285조건의 실제 음성 녹음은 0건.','completed':'285조건 녹음과 분석 완료','capture_completed':'녹음 완료, 분석 대기','incomplete_capture_validation':'녹음 검증이 일부 조건에서 실패하여 미완료'}.get(speech.get('status'),'출력 검증 통과를 조건으로 285조건 계획, 대기 중')],
        ['실제 음성 녹음의 정답','알려진 원음 ID + 개별 원음 자동 VAD + 식별 신호를 통한 도착 시간 추정. 사람이 확인한 발화 시간 주석이 아님.']]))
    b.append('<p>실제 음성 녹음에서는 각 조건의 앞뒤에 식별 신호를 넣어 출력의 도착과 시계 변화를 확인하고, PCM 형식·클리핑·중복 채널·재생 오류를 검사한다. 세 조건이 연속해서 부적격하면 근거 없는 녹음을 계속 정답 자료로 쌓지 않도록 중단한다. 디지털 원음의 SIR을 방에서 실제 수신한 SIR로 바꾸어 표기하지 않으며, 음성 구간 사이의 모든 개별 샘플 전달을 식별 신호만으로 보장한다고 주장하지 않는다.</p>');end()
    section('statistics','10. 통계적 불확실성과 일반화 범위')
    b.append('<p>공개 회의 자료는 회의 단위, 합성 자료는 화자 조합 또는 대상 화자 단위로 관측을 묶어 2,000회 고정 난수 부트스트랩을 수행했다. 같은 음성으로 SIR이나 등록 길이를 여러 번 바꾼 조건을 모두 독립 반복으로 간주하면 신뢰구간이 부당하게 좁아질 수 있다. 합성의 5개 조합은 큰 모집단에 대한 확증적 연구보다 예비 비교의 성격이 강하다.</p>')
    cirows=readcsv(prior/'report/paired_experiment_statistics.csv');selected=[]
    for r in cirows:
        if (r['experiment']=='A2 test' and r['condition']=='community-unknown minus ECAPA-unknown/all') or (r['experiment']=='A3' and r['metric']=='SI_SDRi'):
            scale=100 if r['metric'] in ['DER','cpWER'] else 1;interval=r['ci95']
            label='Community-1 − ECAPA/AHC (화자 수 미제공)' if r['experiment']=='A2 test' else 'SpeakerBeam − 등록음 선택 분리'
            selected.append([r['experiment'],label,r['metric'],number(r['mean']*scale),f'[{number(interval[0]*scale)}, {number(interval[1]*scale)}]',int(r['n_clusters']), '퍼센트포인트' if scale==100 else 'dB'])
    b.append(table(['실험','쌍 비교','지표','군집 평균 차이','95% 구간','군집 수','단위'],selected))
    b.append('<p>장치 녹음별 평균 차이와 회의별 동일 가중 평균 차이는 집계 가중치가 달라 숫자가 정확히 같지 않을 수 있다. 표의 신뢰구간은 후자의 추정량에 대응한다. 여러 방법·지표를 동시에 비교했으므로 탐색적인 95% 구간을 모두 독립적인 유의성 선언으로 읽지 않는다. 반복 수를 결과의 유의성에 맞추어 늘리지 않았다.</p>')
    b.append('<p>공식 split을 사용했다는 사실과 화자·방·기하 조건이 완전히 독립적이라는 사실은 다르다. 공개 자료의 메타데이터가 보장하는 범위만 주장한다. WOLF의 세션 간 동일 인물 관계는 확인되지 않았고, 합성 방 두 개가 새로운 실제 방에 대한 일반화를 보장하지 않는다. 서로 다른 데이터셋에서 수행한 결과도 입력 채널·정답 정의·지표가 달라 단순히 한 표의 순위로 합치지 않는다.</p>');end()
    section('limitations','11. 해석상 제한과 남은 연구')
    b.append(table(['구분','현재 가능한 판단','현재 주장할 수 없는 내용'],[
        ['공식 전사 평가','LibriCSS 지정 구간의 다중 채널 처리 성능 비교','모든 자연 대화 환경에서 같은 개선율이 유지됨'],
        ['실제 회의 화자 분할','동일 NOTSOFAR 입력에서 모델별 오류 비교','모델 용량 차이를 제거한 음색 정보의 순수 인과 효과'],
        ['대상 추출','고정 혼합의 SI-SDRi와 진폭 보정 후 별도 평가','진폭이 보정되지 않은 원 출력 전력으로 보정된 화자 부재 검출 성능을 선언'],
        ['공간 합성','알려진 원음·응답·생성 좌표의 조건별 민감도','정확한 좌표가 없는 현재 UMA-16의 실측 방향 오차'],
        ['텍스트 교정','고정 전사·시간 아래에서 화자 ID 교정의 이득과 손상','내용을 직접 듣지 않은 텍스트 모델의 실제 누락 발화 복구'],
        ['ALM','고정 입력·양자화·프롬프트 아래의 전사와 형식 실패','출력 형식 실패만으로 일반적인 청각 이해 능력을 판정'],
        ['WOLF','자동 참조 기준 탐색 분석과 원 응답 조사','사람 정답 기준의 공식 정확도'],
        ['A/S/L 결합','동일 개발 구간에서의 성능·손상·처리 비용 비교','학습된 선택 정책의 미지 평가 자료 성능 또는 최종 시스템 검증 완료']]))
    b.append('<p>이 표는 앞선 개발 단계의 해석 범위를 보존한 것이다. 추가로 수행한 독립 회의 평가, 고정 기준 평가, 동일 모델 특징 제거 결과와 교정 수락 규칙은 14절에 있다. 이 추가 결과도 원 설계 §19의 최종 적응형 처리 구조 전체를 완성했다는 뜻은 아니다.</p>' if extension_complete else '<p>다음 단계의 연구 의사결정은 근거의 강도를 따라야 한다. 공간 처리는 공식 전사 평가에서 효과를 보였으므로 오류 원인과 채널 조건을 더 세분할 가치가 있다. 언어 교정은 전체 적용보다 수정 가능한 구간의 선택과 잘못된 수정의 거절을 검토해야 한다. 다만 이 제안은 현재 결과를 이용한 연구 방향이며, 선택 정책이 이미 구현·검증되었다는 결론은 아니다.</p>')
    b.append('<p>본 보고서는 완료된 계산과 현재 확보된 자료를 분석한 판본이다. 장비 배치 유지, 독립 좌표 부재, WOLF 사람 주석 부재로 원 설계의 일부 요구 사항은 충족되지 않았다. 현재 허용된 기존 파일 기반 작업은 완료했으며, 새 재생·녹음은 중단된 상태다. 불리한 결과나 실행에 실패한 조건을 삭제하여 완료로 표시하지 않는다.</p>' if offline_complete else '<p>본 보고서는 완료된 계산을 분석하며, 원 설계의 실측 조건과 독립 주석이 없는 항목은 미충족으로 남긴다. 실행 종료를 원 설계 전체 완료로 해석하지 않는다.</p>');end()
    section('reproduce','12. 재현 자료, 원표와 참고 자료')
    b.append('<p>본문 그래프는 저장된 CSV와 결과 JSON에서 다시 생성한다. 각 그림은 SVG·PNG·PDF로도 보존하며, 정답과 예측, 원 모델 응답, 입력 파일, 실행 당시 코드와 자원 기록을 함께 남긴다. 수정이 필요한 지표는 별도 결과로 추가하여 기존 원시 출력을 덮어쓰지 않는다.</p>')
    b.append('<ul><li><a href="index.html">요구 사항별 상태와 전체 자료 목록</a></li><li><a href="../../recovery_20261116/report/index.html">기존 완료 실험의 전체 원표·그래프</a></li><li><a href="../review/audio_schema_correction.csv">ALM 출력 형식 판정 정정표</a></li><li><a href="../tse_amplitude_correction/protocol.json">대상 추출 진폭 정정의 정의</a></li><li><a href="../scope_constraints.json">배치 유지·좌표·WOLF 주석에 대한 사용자 확인 기록</a></li><li><a href="requirements.json">원 설계 요구 사항과 남은 조건</a></li><li><a href="execution_audit.json">예정한 조건과 저장된 결과의 대응 점검</a></li><li><a href="../state.json">작업별 실행 상태</a></li></ul>')
    b.append('<h3>12.1 전체 조건을 확인할 원표</h3><ul>'+''.join('<li>'+link(n)+'</li>' for n in data)+'</ul>')
    b.append('<h3>12.2 추가 세부 그래프</h3>')
    b.append(image(prior/'report/figures/fig1_identity_grid.png','등록 후보 수·겹침·길이의 전체 음색 실험 요약','다른 조건을 평균한 보조 그림이다. 조건이 고정된 본문의 화자 임베딩 그래프와 집계 범위를 구분한다.'))
    b.append(image(prior/'report/figures/fig6_tradeoff.png','복구·손상·처리 시간의 관계','동일 개발 입력에서 계산한 보조 분석이다. oracle 선택 상한은 실제 선택 정책의 성능이 아니다.'))
    b.append('<h3>12.3 자료·모델의 공식 설명</h3><ul>'+''.join('<li><a href="'+u+'">'+esc(t)+'</a></li>' for t,u in [
        ('WOLF corpus — Idiap','https://www.idiap.ch/en/dataset/wolf'),('NOTSOFAR baseline — CHiME-8','https://www.chimechallenge.org/challenges/chime8/task2/baseline'),
        ('RealMAN 공식 저장소','https://github.com/Audio-WestlakeU/RealMAN'),('Community-1 모델 카드','https://huggingface.co/pyannote/speaker-diarization-community-1'),
        ('Qwen2-Audio 모델 카드와 입력 예제','https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct'),('MCoRec 공식 baseline','https://github.com/MCoRec/mcorec_baseline')])+'</ul>')
    b.append('<p class="source">원 설계: multispeaker_research_design_and_spatial_features.md. 연구 목적·범위는 설계 문서에서, 수치와 그래프는 실행 산출물에서 가져왔다. 이 보고서의 자동 집계가 독립 실측이나 사람의 주석을 대신하지는 않는다.</p>');end()
    if offline_complete:
        section('offline','13. 새 재생·녹음 없이 완료한 추가 작업')
        b.append('<p>이번 요청의 범위는 기존 파일을 이용해 자동 수행할 수 있는 계산과 자료 정리다. 이미 완료된 공개 자료 모델 추론과 합성 실험은 반복하지 않았다. 아래 항목은 새 음향 출력, 새 녹음, 믹서 설정 변경 없이 완료했다.</p>')
        b.append(table(['작업','처리 범위','산출물'],[
            ['보정된 대상 화자 추출의 세부 분석','기존 400조건·2방법, 집계 24행, 방법 간 paired 대조 12개','조건별 WER·원표·신뢰구간·대상 부재 점수 분포'],
            ['미등록 화자 검출','Clean/WOLF × 후보 수 5종 × 길이 5종 = 50조건','EER·minDCF 원표와 길이별 곡선'],
            ['추가 녹음의 공간 특징','중단 전에 완료한 순차 녹음 10건','채널 레벨·GCC 시간차·반복 IPD·공분산'],
            ['WOLF 독립 주석 검토 준비','14개 녹음·후보 4,164행·헤드셋 전체 구간 156개','후보 수정·누락 추가·전체 구간 검토 양식과 가져오기 프로그램'],
            ['원 설계와 결과 대조','기존 소프트웨어 실행 점검과 이번 산출물의 대응','완료 범위·미충족 조건·참조 파일 목록']]))
        b.append('<p><strong>WOLF 주석 상태는 여전히 미검증이다.</strong> 후보 발화만 수정하면 자동 전사가 놓친 발화가 빠질 수 있으므로, 헤드셋별 전체 구간을 검토하고 누락 발화를 추가하도록 양식을 보완했다. 미작성 양식은 정답으로 가져올 수 없고, 사람의 검토자·시간·화자·전사 확인이 필요하다. 준비된 가져오기 프로그램은 이런 형식 요건을 확인할 뿐, 검토자의 선언이 사실인지 독립적으로 판정하지 않는다. 자동 ASR 단어 시간을 사람의 주석으로 복사하지 않는다.</p>')
        b.append('<p>원 설계의 실측 거리·방·이동, 독립적인 마이크·음원 좌표, 실제 285조건 음성 녹음은 현재 범위에서 완료할 수 없다. WOLF의 사람 주석과 선택적인 독립 청취 판정도 자동 계산으로 대체하지 않는다. 따라서 <strong>수행 가능한 파일 기반 후처리 완료</strong>와 <strong>원 설계 전체 완료</strong>는 구분한다.</p>')
        b.append('<ul><li><a href="../../offline_completion_20261116/index.html">이번 작업 전체 자료와 완료 범위</a></li><li><a href="../../offline_completion_20261116/statistics/tse_corrected_subgroups.csv">보정된 대상 추출 조건별 원표</a></li><li><a href="../../offline_completion_20261116/statistics/tse_paired_subgroups.json">paired 신뢰구간</a></li><li><a href="../../offline_completion_20261116/statistics/tse_absence_thresholds.csv">고정된 전력 기준별 존재·부재 판정 비율</a></li><li><a href="../../offline_completion_20261116/statistics/unknown_speaker_detection.csv">미등록 화자 검출 50조건 원표</a></li><li><a href="../../offline_completion_20261116/wolf_reference_review/index.html">WOLF 독립 주석 작성 안내와 양식</a></li></ul>');end()
    if extension_complete:
        section('extension','14. 독립 평가·신뢰도 보정·신경망 채널 비교·공통 모델')
        b.append((extension/'report/section.html').read_text());end()
        figure_number+=extension_complete['figures']
    css='''body{margin:0;color:#1c2933;background:#edf0f3;font:16px/1.8 "Noto Sans CJK KR","Noto Sans CJK JP",sans-serif}main{max-width:1060px;margin:30px auto;padding:56px 64px;background:white;box-shadow:0 4px 24px #19273412}h1{font-size:35px;line-height:1.35;margin:10px 0}h2{font-size:25px;border-bottom:2px solid #24647b;padding-bottom:10px;margin-top:56px}h3{font-size:19px;margin-top:32px}p{margin:16px 0}a{color:#17647f;text-decoration:none}a:hover{text-decoration:underline}.eyebrow,.source{font-size:12px;color:#5d6a76}.subtitle{font-size:20px;color:#415765}.status,.pending{background:#fff6df;border-left:4px solid #ce9a35;padding:14px 18px;font-size:14px}nav{background:#f1f6f8;padding:24px;margin:32px 0}nav ol{columns:2;padding-left:22px}nav li{break-inside:avoid;margin:6px 0}.table{overflow-x:auto;margin:24px 0}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.65}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #d8e0e5;vertical-align:top}th{background:#eaf0f4;font-weight:700}tr:nth-child(even){background:#f8fafb}figure{margin:30px 0;padding:16px 0;border-top:1px solid #d8e0e5;border-bottom:1px solid #d8e0e5}figure svg,figure img{display:block;width:100%;height:auto}figcaption{font-size:13px;line-height:1.7;margin-top:14px;color:#3d505e}strong{font-weight:700}li{margin:8px 0}footer{font-size:12px;color:#697782;border-top:1px solid #ddd;margin-top:45px;padding-top:16px}@media(max-width:800px){main{padding:24px;margin:0}nav ol{columns:1}h1{font-size:28px}}@page{size:A4;margin:16mm 15mm 18mm}@media print{body{background:white;font-size:10pt;line-height:1.7}main{margin:0;padding:0;max-width:none;box-shadow:none}h1{font-size:23pt}h2{font-size:17pt;break-before:page;margin-top:0}h3{font-size:12pt;break-after:avoid}nav{font-size:9pt}table{font-size:8pt}th,td{padding:6px 7px}thead{display:table-header-group}tr,figure{break-inside:avoid}figure{padding:8px 0}figcaption{font-size:8pt}.source{font-size:7.5pt}a{color:inherit;text-decoration:none}p{orphans:3;widows:3}.pending,.status{font-size:9pt}}'''
    css+='@page{@bottom-right{content:counter(page) " / " counter(pages);font:8pt sans-serif;color:#697782}@bottom-left{content:"다중 화자 음성 복원 실험 상세 보고서";font:7.5pt "Noto Sans CJK KR",sans-serif;color:#697782}}'
    document='<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>다중 화자 음성 복원 실험 상세 보고서</title><style>'+css+'</style></head><body><main>'+''.join(b)+'<footer>작성 시각: '+timestamp+' · 자료 범위와 정정 이력은 본문과 연결된 원자료를 참조.</footer></main></body></html>'
    path=out/'research_report.html';tmp=path.with_suffix('.html.tmp');tmp.write_text(document);tmp.replace(path)
    dump(out/'research_report_receipt.json',dict(updated=timestamp,generated_figures=len(figures),embedded_legacy_figures=2,total_embedded_figures=figure_number,offline_followup_complete=bool(offline_complete),
        source_run=str(prior),supplementary_run=str(root),state='execution_ended' if ended else 'interim',
        report='research_report.html',unverified_WOLF_reference=True,physical_angles_not_invented=True,
        amplitude_correction_complete=bool(amplitude),fusion_A_SL_contrast=difference,extension_complete=extension_complete))
    scientific_state=dict(stages={k:v.get('status') for k,v in state.items()},
        figures=read(out/'research_figures/figures.json',{}).get('signature'),amplitude=amplitude,diagnostic=diagnostic,speech=speech,
        report_source=Path(__file__).read_text(),offline_completion=offline_complete,offline_statistics=offline_stats,extension=extension_complete,extension_text=(extension/'report/section.html').read_text() if extension_complete else None)
    pdf_signature=hashlib.sha256(json.dumps(scientific_state,sort_keys=True).encode()).hexdigest()
    refresh_pdf=pdf or ((out/'research_report.pdf').exists() and read(out/'pdf_receipt.json',{}).get('signature')!=pdf_signature)
    if refresh_pdf:
        with tempfile.TemporaryDirectory(prefix='asl-report-browser-') as profile:
            destination=out/'research_report.export.pdf'
            command=['google-chrome','--headless=new','--disable-gpu','--disable-dev-shm-usage','--no-pdf-header-footer',
                '--user-data-dir='+profile,'--print-to-pdf='+str(destination),path.as_uri()]
            result=subprocess.run(command,capture_output=True,text=True,timeout=90)
            (out/'pdf_export.log').write_text(result.stdout+'\n'+result.stderr)
            if result.returncode or not destination.exists():raise RuntimeError('PDF export failed; HTML remains available')
            destination.replace(out/'research_report.pdf');dump(out/'pdf_receipt.json',dict(signature=pdf_signature,updated=timestamp))
    print(json.dumps(dict(report=str(path),figures=len(figures),pdf=(out/'research_report.pdf').exists())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);p.add_argument('--pdf',action='store_true')
    a=p.parse_args();build(a.run,a.prior,a.pdf)
