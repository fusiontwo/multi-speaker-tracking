"""Organize the completed research evidence into a reader-facing final report.

Run with system python3 (BeautifulSoup is provided by the host). No inference,
recording, playback, or scientific re-scoring is performed by this script.
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/completion_20261116/report/research_report.html'
OUT = ROOT / 'results/final_report_20261117'
EXT = ROOT / 'results/extension_20261116'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    def cells(values, tag):
        return ''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in values)
    return ('<div class="table"><table><thead><tr>' + cells(headers, 'th') +
            '</tr></thead><tbody>' + ''.join('<tr>' + cells(r, 'td') + '</tr>' for r in rows) +
            '</tbody></table></div>')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = BeautifulSoup(SOURCE.read_text(), 'html.parser')
    source_figures = len(original.find_all('figure'))
    source_tables = [str(t) for s in original.select('main > section') for t in s.find_all('table')]
    summary = read(EXT / 'report/summaries.json')
    contrasts = read(EXT / 'report/paired_contrasts.json')
    completion = read(EXT / 'completion.json')
    assert completion['status'] == 'completed'
    assert sha(SOURCE) == completion['report_sha256']
    now = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
    doc = BeautifulSoup('<!doctype html><html lang="ko"><head><meta charset="utf-8">'
                        '<meta name="viewport" content="width=device-width,initial-scale=1">'
                        '<title>다중 화자 음성 복원 연구 — 최종 결과 보고서</title></head>'
                        '<body><main></main></body></html>', 'html.parser')
    body = doc.main
    nav_entries = []

    def append_raw(parent, text):
        fragment = BeautifulSoup(text, 'html.parser')
        for child in list(fragment.contents):
            parent.append(child.extract())

    def section(identity, title, intro=None, appendix=False):
        s = doc.new_tag('section', id=identity)
        if appendix:
            s['class'] = 'appendix'
        h = doc.new_tag('h2'); h.string = title; s.append(h); body.append(s)
        nav_entries.append((identity, title))
        if intro:
            append_raw(s, '<p class="lead">' + intro + '</p>')
        return s

    def source_nodes(identity):
        s = original.find('section', id=identity)
        return [copy.deepcopy(x) for x in s.contents if not (isinstance(x, Tag) and x.name == 'h2')]

    def blocks(identity):
        result = {}; current = 'intro'; result[current] = []
        for node in source_nodes(identity):
            if isinstance(node, Tag) and node.name == 'h3':
                current = node.get_text().split(' ', 1)[0]; result[current] = []
            result[current].append(node)
        return result

    def add_nodes(parent, nodes, heading=None, identity=None):
        if identity:
            target = doc.new_tag('div', id=identity); parent.append(target)
        else:
            target = parent
        nodes = copy.deepcopy(nodes)
        if heading:
            first = next((x for x in nodes if isinstance(x, Tag) and x.name in ['h3', 'h4']), None)
            if first:
                first.clear(); first.string = heading
            else:
                h = doc.new_tag('h3'); h.string = heading; target.append(h)
        for n in nodes:
            target.append(n)

    def row(key, condition):
        return next(v for v in summary[key] if v['condition'] == condition)

    def pct(v):
        return f'{100 * v:.2f}'

    def comparison(study, left, right, metric):
        return next(v for v in contrasts if (v['study'], v['left'], v['right'], v['metric']) ==
                    (study, left, right, metric))

    def difference(r):
        return f"{100*r['mean']:+.2f} pp [95% CI {100*r['low']:+.2f}, {100*r['high']:+.2f}]"

    d = comparison('D', 'A+S', 'A+S+L', 'cpwer')
    common = comparison('common', 'A+S_unknown', 'A+S+L_unknown', 'cpwer')
    gate = comparison('confidence', 'before', 'gated', 'wder')
    channels = comparison('neural', 'mvdr_2ch', 'mvdr_16ch', 'wer')
    present = [r for r in summary['A3'] if r['target_present']]

    def tse(method, key):
        rows = [r for r in present if r['method'] == method]
        return sum(r[key] * r['n'] for r in rows) / sum(r['n'] for r in rows)

    # This front matter replaces the chronological overview; all evidence remains below.
    append_raw(body, f'''<header class="cover"><p class="eyebrow">연구 결과 · 최종 편집본 · {now}</p>
    <h1>다중 화자 음성 복원과<br>화자 할당</h1>
    <p class="subtitle">음향적 화자 특성, 다중 마이크 공간 정보, 언어 문맥의 효과와 한계</p>
    <p class="cover-note">원 계획에 따른 실험 결과·통계·그래프·미완료 조건을 통합한 상세 보고서</p>
    <div class="facts"><div><b>129</b><span>추가 평가 회의</span></div>
    <div><b>516</b><span>회의별 고정 평가 구간</span></div>
    <div><b>43</b><span>결과 그림</span></div>
    <div><b>19 / 19</b><span>추가 실행 점검 통과</span></div></div>
    <div class="scope"><strong>완료 범위</strong><p>2026-11-17 03:52까지 추가 소프트웨어 실행 14단계를 완료했다.
    이 판본은 저장된 결과를 연구 주제별로 재구성한 것이며, 새로운 모델 실험이나 장치 재생·녹음은 수행하지 않았다.</p>
    <p>원 계획 전체의 완료를 뜻하지 않는다. 현장 좌표·거리·이동·방 변경 실측, 실제 음성 재생 285조건,
    WOLF 사람 정답 주석과 독립 청취 평가, 충분한 검정력을 갖춘 확증 평가 및 원 계획 19절의 후속 시스템 구현은 남아 있다.</p></div>
    <p class="reading">처음 읽는 경우: <a href="#conclusions">1장 최종 판단</a> →
    <a href="#design">2장 자료와 평가 방법</a> → 관심 실험의 3–6장 →
    <a href="#limitations">9장 완료 범위와 남은 조건</a> 순서로 읽는다.
    개발 단계 결과와 정정 이력은 부록에 분리했다. 서로 다른 자료·집계 방식의 점수를 하나의 순위로 비교하지 않는다.</p></header>''')
    nav = doc.new_tag('nav'); body.append(nav)
    ext = blocks('extension'); acoustic = blocks('acoustic'); spatial = blocks('spatial')
    repro = blocks('reproduce')

    s = section('conclusions', '1. 연구 목적과 최종 판단',
                '연구 질문은 “누가, 언제, 무엇을 말했는가”를 복원할 때 음향적 화자 특성·공간 정보·언어 문맥이 각각 어떤 이득과 오류를 만드는가이다. '
                '기능을 실행했다는 사실과 성능이 개선되었다는 판단을 구분한다.')
    # Preserve the original terminology explanation, without promoting historical findings.
    q = original.find('section', id='question')
    for p in q.find_all('p', recursive=False)[:3]:
        s.append(copy.deepcopy(p))
    append_raw(s, '<h3>1.1 핵심 결과와 판단 범위</h3>')
    append_raw(s, table(['연구 질문', '관측 결과', '해석'], [
        ['공간 처리가 전사 오류를 줄였는가?', 'LibriCSS 공식 평가 WER: 원음 15.17% → 다중 채널 분리·MVDR 8.08%',
         '해당 공개 자료와 구현에서 개선했다. 현재 UMA-16 배치의 실측 성능을 뜻하지 않는다. 4.1절.'],
        ['언어 문맥을 추가하면 항상 유리한가?',
         f"기존 파이프라인 cpWER: A+S {pct(row('D','A+S')['cpwer'])}% → A+S+L {pct(row('D','A+S+L')['cpwer'])}%; 차이 {difference(d)}",
         '추가 평가에서는 오류가 증가했다. 언어 교정을 모든 구간에 적용할 근거가 없다. 6장.'],
        ['동일 모델에서도 언어 특징의 이득이 있는가?',
         f"공통 모델 cpWER: A+S {pct(row('common','A+S_unknown')['cpwer'])}% → A+S+L {pct(row('common','A+S+L_unknown')['cpwer'])}%; 차이 {difference(common)}",
         '평균은 소폭 감소했지만 신뢰구간이 0을 포함한다. 일관된 추가 이득을 확인하지 못했다. 6장.'],
        ['대상 화자 추출은 유효한가?',
         f"대상 존재 200조건 WER: SpeakerBeam {pct(tse('speakerbeam','wer'))}%, 분리 후 등록음 선택 {pct(tse('blind_css_enrollment_selection','wer'))}%",
         '같은 진폭 처리와 독립 평가 화자 조건에서 추출 품질의 이득을 보였다. 대상 존재 검출은 별도 문제이며 검출률이 낮았다. 3.2절.'],
        ['마이크 수를 늘리면 계속 좋아지는가?',
         f"동일 신경망+MVDR WER: 2채널 {pct(row('neural','mvdr_2ch')['wer'])}%, 4채널 {pct(row('neural','mvdr_4ch')['wer'])}%, 8채널 {pct(row('neural','mvdr_8ch')['wer'])}%, 16채널 {pct(row('neural','mvdr_16ch')['wer'])}%",
         f'단조 개선이 아니다. 16채널−2채널 차이는 {difference(channels)}로 불확실하다. 측정 응답 합성음의 결과다. 4.3절.'],
        ['오디오 언어 모델의 출력 지시가 영향을 주는가?',
         '같은 129개 음원의 단어 다중집합 Recall: 화자별 JSON 1.56%, 일반 전사 67.56%, 단일 text JSON 70.73%',
         '복잡한 출력 형식의 실패를 일반적인 음성 인식 능력 부족과 구분해야 한다. 이 지표는 단어 순서·화자 정확도를 평가하지 않는다. 5.2절.'],
    ]))
    append_raw(s, '<p>오류율은 낮을수록 좋다. pp는 퍼센트포인트, CI는 신뢰구간이다. 위 차이는 모두 “추가 조건 − 기준 조건”이다. '
               '예를 들어 +2.05 pp는 오류율이 2.05퍼센트포인트 증가했다는 뜻이다. 표의 행마다 평가 자료와 지표가 다르므로 행 사이의 숫자를 직접 비교하지 않는다.</p>')
    append_raw(s, '<h3>1.2 실용적인 의미</h3><p><strong>음향·공간 처리를 중심으로 구성하고 언어 교정은 손상 위험을 함께 평가해야 한다.</strong> '
               '이번 비교에서 언어 교정을 무조건 적용하면 기존 정답을 훼손했다. 신뢰도 기준으로 교정 수락을 제한하자 손상은 줄었지만, '
               f'교정 전 대비 WDER 차이 {difference(gate)}는 일관된 개선을 입증하지 못했다. '
               '이 규칙은 생성된 응답을 사후 수락하는 방식이므로 언어 모델 실행 비용을 줄였다는 의미도 아니다.</p>'
               '<p>추출된 파형의 전사 품질과 “대상 화자가 실제로 존재하는가”는 별도로 검증해야 한다. '
               'SpeakerBeam의 고정 존재 검출 기준은 실제 대상 200건 중 23건만 수락했고, 부재 200건 중 4건을 오수락했다. '
               '낮은 오수락률만으로 실용적인 검출기로 평가할 수 없다.</p>'
               '<p>실제 오류 탐지에서도 정상 문맥 조건의 시간·종류 일치 탐지는 정답 사건 1,071건 중 1건이었다. '
               '언어 모델이 오류를 의심하거나 재검증을 요청한 사실을 실제 발화 복구 성공으로 계산하지 않았다. '
               '자동 선택·재처리를 결합한 최종 시스템의 성능은 이번 실행만으로 입증되지 않는다.</p>')

    s = section('design', '2. 자료, 실험 설계와 평가 방법')
    add_nodes(s, source_nodes('design'))
    add_nodes(s, ext['14.1'], '2.5 추가 평가의 표본과 데이터 분리', identity='extension')
    add_nodes(s, source_nodes('metrics'), '2.6 평가 지표와 집계 원칙', identity='metrics')
    append_raw(s, '<h3>2.7 표와 그림의 표기</h3>' + table(['표기', '의미'], [
        ['A', '음향적 화자 특성: 주로 화자 임베딩이 제공하는 음색 정보'],
        ['S', '공간 정보: 마이크 간 위상·시간차·공분산 등을 이용한 처리'],
        ['L', '언어 정보: 전사 및 발화 문맥 또는 언어 모델 표현'],
        ['None', '비교 기준 조건. 해당 실험의 추가 A/S/L 특징을 제공하지 않음; 공통 ASR까지 제거한 조건은 아님'],
        ['개발 자료 / 평가 자료', '기준·모델을 결정하는 자료 / 고정된 기준을 적용하여 평가하는 자료'],
        ['정답 화자 수 제공 / 미제공', '정답 수를 사용한 조건 / 화자 수를 추정하는 조건. 서로 다른 운용 전제'],
        ['측정 응답 합성음', '기존에 측정한 전달응답을 디지털 원음에 적용한 혼합. 새 현장 발화 녹음과 구분'],
        ['—', '해당 지표가 정의되지 않거나 그 조건에 적용되지 않음. 성능이 0이라는 뜻이 아님'],
    ]))

    s = section('acoustic', '3. 음향적 화자 특성: 식별, 대상 추출과 화자 분할',
                '3.1–3.2절은 개발 자료와 다른 화자의 평가 결과이며, 3.3절은 공개 회의의 모델 비교다. '
                '초기 개발 자료 결과와 진폭 처리 정정은 부록 A에 보존했다.')
    add_nodes(s, ext['14.2'], '3.1 화자 식별과 고정된 검출 기준')
    add_nodes(s, ext['14.3'], '3.2 대상 화자 추출: 품질, 누설과 대상 부재')
    add_nodes(s, acoustic['4.2'], '3.3 공개 회의의 화자 분할 모델 비교')

    s = section('spatial', '4. 공간 정보: 전사, 채널 수, 방향 추정과 추적',
                '공개 실측 자료, 측정 전달응답을 이용한 합성, 좌표를 생성한 시뮬레이션을 구분한다. '
                '현재 UMA-16 배치에서 좌표 정답을 측정한 실험으로 바꾸어 해석하지 않는다.')
    for key, title in [('5.1','4.1 LibriCSS 공식 전사 평가'), ('5.2','4.2 16채널 녹음의 관측 정보')]:
        add_nodes(s, spatial[key], title)
    add_nodes(s, ext['14.4'], '4.3 동일 신경망의 2·4·8·16채널 비교')
    for key, title in [('5.3','4.4 측정 전달응답을 이용한 공간 분리'),
                       ('5.4','4.5 공개 실측 자료의 이동 음원 방향 추정'),
                       ('5.5','4.6 합성 다화자의 이동과 위치 교차')]:
        add_nodes(s, spatial[key], title)

    s = section('language', '5. 언어 정보: 화자 교정, 오류 탐지와 직접 음성 입력',
                '개발 단계의 프롬프트 탐색과 본 평가를 구분했다. 아래 결과는 고정한 평가 자료와 요청 조건에서 얻었으며, '
                '개발 단계의 결과·형식 판정 정정은 부록 B에 있다.')
    add_nodes(s, ext['14.5'], '5.1 문맥을 이용한 화자 교정과 신뢰도 보정')
    add_nodes(s, ext['14.6'], '5.2 실제 오류 탐지와 오디오 언어 모델')

    s = section('fusion', '6. 음향·공간·언어 정보의 결합',
                '기존 처리 방법의 여덟 조합과, 가중치를 공유하는 하나의 학습 모델에서 특징을 제거한 여덟 조합을 별도로 평가했다. '
                '서로 다른 처리 구조의 절대 점수 차이를 특정 정보 하나의 인과 효과로 해석하지 않는다.')
    add_nodes(s, ext['14.7'], '6.1 기존 파이프라인과 동일 모델의 특징 제거 비교')

    s = section('statistics', '7. 통계적 불확실성과 일반화 범위')
    add_nodes(s, ext['14.8'], '7.1 추가 평가의 대응 차이와 신뢰구간')
    add_nodes(s, source_nodes('statistics'), '7.2 기존 공개 자료 비교의 불확실성')

    s = section('field', '8. WOLF 자료와 현재 UMA-16 배치의 증거',
                '이 장은 확보된 녹음과 과거 현장 진단의 기록이다. 이번 보고서 정리 과정에서 장치를 작동하지 않았다. '
                'WOLF 자동 참조를 사람 정답으로 간주하거나, 근사 배치 도식에서 실측 좌표를 만들어내지 않았다.')
    add_nodes(s, source_nodes('wolf'), '8.1 WOLF 탐색 평가와 사람 정답 주석의 부재', identity='wolf')
    append_raw(s, '<h3>8.2 현재 배치의 실측 기록과 한계</h3>')
    add_nodes(s, source_nodes('physical'), identity='physical')
    # The physical source already contains a later subsection; renumber it separately below.

    s = section('limitations', '9. 완료 범위, 미완료 조건과 연구 결론')
    add_nodes(s, ext['14.9'], '9.1 원 계획에 대해 완료되지 않은 항목')
    append_raw(s, '<h3>9.2 실행 완료의 근거</h3>' + table(['범위', '완료 근거', '해석'], [
        ['추가 소프트웨어 실행', '14단계 종료, 예정 파일·평가 조건 점검 19/19 통과', '계산 산출물이 선언한 범위에 존재한다는 뜻이며 성능의 우수성을 보증하지 않음'],
        ['독립 평가 확대', '129개 평가 회의, 고정 구간 516개; 다른 화자 40명의 clean 평가', '이전 공개 기본 결과를 확인한 적이 있어 완전히 비공개로 유지한 최종 시험은 아님'],
        ['자료·기준 고정', '회의 분리, 평가 구간, 검출 임곗값, 교정 수락 기준과 모델 해시 보존', '평가 결과에 맞춰 운용 기준을 다시 선택하지 않음'],
        ['결과와 정정 이력', '원 응답, 파형, CSV, 실행 소스 사본, 로그, 기존 판본 보존', '초기 오류를 삭제하거나 개선된 결과만 선택하여 보고하지 않음'],
        ['원 계획 전체', '미완료 조건을 9.1절에 명시', '현장·주석·확증 평가·후속 연구 구조는 별도 작업으로 남음'],
    ]))
    append_raw(s, '<h3>9.3 최종 결론</h3><p>이번 연구에서는 공개 자료와 통제 합성에서 공간 처리와 음향적 화자 특성의 유용성을 확인했다. '
               '그러나 마이크 수 증가가 항상 성능을 개선하지 않았고, 언어 문맥을 무조건 적용하면 기존 정답을 손상할 수 있었다. '
               '화자 교정의 수락 기준과 동일 모델 특징 제거 비교를 추가했지만, 언어 정보의 일관된 추가 이득이나 최종 적응형 시스템의 실용 성능을 입증한 단계는 아니다.</p>'
               '<p>따라서 이 보고서의 성과는 원 설계의 실험 질문에 대해 재현 가능한 비교 결과와 실패 조건을 확보한 데 있다. '
               '현장 실측과 사람 정답이 없는 부분, 표본 독립성과 검정력의 한계, 후속 시스템 설계 가설은 결과와 분리하여 남긴다.</p>')

    s = section('reproduce', '10. 원자료, 재현 방법과 참고 자료')
    append_raw(s, '<p>본 최종본은 기존 결과를 재편집한 보고서다. 수치·표·그래프를 새 모델 결과로 교체하지 않았다. '
               '추가 평가의 원표와 부트스트랩 결과는 아래에서 확인할 수 있다.</p><ul>'
               '<li><a href="../../extension_20261116/report/research_extension.html">추가 평가 전체 원표: CSV 38개와 개별 그래프</a></li>'
               '<li><a href="../../extension_20261116/report/paired_contrasts.json">추가 평가의 대응 차이와 신뢰구간</a></li>'
               '<li><a href="../../extension_20261116/report/execution_audit.json">추가 실행 점검 19개</a></li>'
               '<li><a href="../../extension_20261116/completion.json">추가 실행 완료 기록</a></li>'
               '<li><a href="research_report.html">이전 통합 판본: 2026-11-17 03:52 작성</a></li></ul>')
    add_nodes(s, repro['intro'])
    add_nodes(s, repro['12.1'], '10.1 기존 실험의 전체 원표')
    add_nodes(s, repro['12.3'], '10.2 자료와 모델의 공식 설명')

    s = section('appendix-a', '부록 A. 화자 식별·대상 추출의 개발 결과와 정정 이력',
                '이 부록의 개발 자료 결과는 본문의 독립 평가 결과와 별도다. 같은 자료에서 정한 기준의 기술 통계와 '
                '평가 자료에 고정 기준을 적용한 결과를 혼동하지 않는다. 대상 추출의 초기 진폭 처리 오류와 정정 결과도 보존했다.', True)
    add_nodes(s, acoustic['4.1'], 'A.1 개발 자료의 화자 임베딩 견고성')
    add_nodes(s, acoustic['4.3'], 'A.2 개발 자료의 대상 추출과 진폭 처리 정정')
    add_nodes(s, repro['12.2'], 'A.3 기존 개발 실험의 보조 그래프')

    s = section('appendix-b', '부록 B. 언어 모델의 개발 결과와 출력 형식 정정',
                '아래는 추가 평가 이전에 실행한 개발 비교다. 본문의 5장에 평가 자료 확대와 고정 기준 결과를 제시했다.', True)
    add_nodes(s, source_nodes('language'))
    s = section('appendix-c', '부록 C. 정보 결합의 초기 개발 결과',
                '개발 구간의 결과와 후속 129개 회의 평가를 구분하기 위해 초기 분석을 보존했다. 최종 판단에는 본문 6–7장을 함께 사용한다.', True)
    add_nodes(s, source_nodes('fusion'))
    s = section('appendix-d', '부록 D. 이전 판단·제약 기록과 주석 준비',
                '실행 당시의 판단과 후처리 기록이다. 이후 추가 실험으로 보완된 사항의 현재 상태는 본문 3–9장을 우선한다.', True)
    add_nodes(s, source_nodes('question'), 'D.1 추가 평가 이전의 판단')
    add_nodes(s, source_nodes('limitations'), 'D.2 개발 단계의 해석 범위')
    add_nodes(s, source_nodes('offline'), 'D.3 기존 파일 분석과 WOLF 주석 검토 준비', identity='offline')

    # Normalize subsection numbering and stale cross-references, leaving figure data untouched.
    renames = {'9.1 중단 이전 추가 측정과 저장 파일 분석': '8.3 중단 이전 추가 측정과 저장 파일 분석',
               '6.1 텍스트 문맥만으로 화자 ID를 교정할 수 있는가?': 'B.1 텍스트 문맥에 의한 화자 교정',
               '6.2 오류를 알아차리는 것과 발화를 복구하는 것은 다르다': 'B.2 오류 탐지와 실제 발화 복구',
               '6.3 원음을 직접 입력한 ALM의 본 비교': 'B.3 개발 자료의 오디오 언어 모델 비교',
               '6.4 잘못된 텍스트 힌트를 따르는가?': 'B.4 잘못된 텍스트 힌트의 영향'}
    for h in doc.find_all(['h3', 'h4']):
        if h.get_text() in renames:
            h.string = renames[h.get_text()]
    replacements = [('14.7–14.8절', '6–7장'), ('14.6절', '5.2절'), ('14절', '본문 3–7장'),
                    ('9절 참조', '8장 참조'), ('본 보고서의 1–13절', '이전 통합 판본의 1–13절')]
    def readable_labels(text):
        text = re.sub(r'\b(None|A\+S\+L|A\+S|A\+L|S\+L|A|S|L)_(unknown|known)\b',
                      lambda m: ('기준' if m[1] == 'None' else m[1]) +
                      (' · 화자 수 미제공' if m[2] == 'unknown' else ' · 정답 화자 수 제공'), text)
        return text.replace('SI_SDRi', 'SI-SDRi')
    for node in list(doc.find_all(string=True)):
        if node.find_parent('svg') or node.parent.name in ['style', 'script']:
            continue
        text = str(node)
        for old, new in replacements:
            text = text.replace(old, new)
        text = readable_labels(text)
        if text != str(node):
            node.replace_with(text)

    # Every local source link was relative to the old report. Resolve before relocating.
    for a in doc.find_all('a', href=True):
        u = urlparse(a['href'])
        if u.scheme or u.netloc or not u.path:
            continue
        target = (SOURCE.parent / unquote(u.path)).resolve()
        a['href'] = os.path.relpath(target, OUT) + (('#' + u.fragment) if u.fragment else '')
    for a in doc.select('a[href="#extension"]'):
        a['href'] = '#design'

    # Continuous figure numbering and unique SVG identifiers prevent cross-figure ID collisions.
    for i, fig in enumerate(doc.find_all('figure'), 1):
        fig['id'] = f'figure-{i}'
        cap = fig.find('figcaption')
        if cap:
            strong = cap.find('strong')
            if strong:
                title = re.sub(r'^그림\s+\d+\.\s*', '', strong.get_text())
                strong.string = f'그림 {i}. {title}'
            else:
                tag = doc.new_tag('strong'); tag.string = f'그림 {i}. '; cap.insert(0, tag)
        svg = fig.find('svg')
        if svg:
            mapping = {t['id']: f'f{i}-{t["id"]}' for t in svg.find_all(id=True)}
            for t in svg.find_all(True):
                if t.get('id') in mapping:
                    t['id'] = mapping[t['id']]
                for attr, value in list(t.attrs.items()):
                    if not isinstance(value, str):
                        continue
                    value = re.sub(r'url\(#([^)]*)\)', lambda m: 'url(#' + mapping.get(m[1], m[1]) + ')', value)
                    if attr in ['href', 'xlink:href'] and value.startswith('#'):
                        value = '#' + mapping.get(value[1:], value[1:])
                    t[attr] = value
    for i, t in enumerate(doc.find_all('table'), 1):
        t['data-table-number'] = str(i)

    append_raw(nav, '<h2>목차</h2><ol>' + ''.join('<li><a href="#' + key + '">' + html.escape(title) + '</a></li>'
               for key, title in nav_entries) + '</ol>')
    append_raw(body, f'<footer>최종 편집: {now} · 실험 종료: 2026-11-17 03:52 KST · '
               '원자료와 이전 판본은 보존했다. 본문은 실행 결과이며 후속 제안은 검증된 성능과 구분한다.</footer>')
    css = original.style.get_text() + '''
    h1{font-size:42px;letter-spacing:-1px}.cover .subtitle{font-size:21px;max-width:760px}
    .cover-note{color:#526b7b}.facts{display:flex;gap:12px;margin:34px 0}.facts>div{flex:1;background:#edf5f7;padding:18px;border-top:3px solid #24647b}
    .facts b{display:block;font-size:26px;color:#17586d}.facts span{font-size:12px}
    .scope{padding:18px 22px;background:#fff8e8;border-left:4px solid #c49532;font-size:14px}.scope p{margin:8px 0}
    .reading{font-size:14px;color:#526675}.lead{padding:14px 18px;background:#edf5f7;border-left:3px solid #24647b}
    nav h2{border:0;margin:0 0 18px;break-before:auto}nav ol{columns:1;list-style:none;padding:0}nav li{border-bottom:1px solid #d7e2e9;padding:4px}
    th{word-break:keep-all}p{word-break:keep-all;overflow-wrap:break-word}thead{display:table-header-group}
    .appendix>h2{border-color:#75838b;color:#52616a}.appendix>.lead{background:#f2f4f5;border-color:#75838b}
    @media print{.cover{break-after:page}h1{font-size:30pt}.cover .subtitle{font-size:16pt}.cover .eyebrow{margin-top:7mm}
    .facts{margin:10mm 0}.facts>div{padding:11px}.facts b{font-size:21pt}.facts span{font-size:8pt}
    .scope,.reading{font-size:9pt}.cover .scope{margin-top:8mm}.cover .reading{margin-top:9mm}
    nav{break-after:page;margin:0;background:white;padding:5mm 0}nav h2{font-size:18pt}nav li{margin:3px 0;padding:4px}
    section>h2{break-before:page}h3{break-after:avoid}h2{break-after:avoid}p.lead{font-size:9pt}
    table{font-size:8pt}thead{break-after:avoid}figure{max-width:100%}.table{overflow:visible}
    @page{@bottom-left{content:"다중 화자 음성 복원 연구 · 최종 결과 보고서"}}}
    '''
    style = doc.new_tag('style'); style.string = css; doc.head.append(style)

    ids = [t['id'] for t in doc.find_all(id=True)]
    assert len(ids) == len(set(ids)), 'Duplicate document IDs'
    bad = []
    for a in doc.find_all('a', href=True):
        u = urlparse(a['href'])
        if u.scheme or u.netloc:
            continue
        if u.path and not (OUT / unquote(u.path)).exists():
            bad.append(a['href'])
        if not u.path and u.fragment and u.fragment not in ids:
            bad.append(a['href'])
    assert not bad, bad
    assert len(doc.find_all('figure')) == source_figures == 43

    # Verify each original evidence table survived intact, allowing only explained text references.
    def normalized_table(t):
        text = t.get_text(' ', strip=True)
        for old, new in replacements:
            text = text.replace(old, new)
        return readable_labels(text)
    final_tables = [normalized_table(t) for t in doc.find_all('table')]
    missing_tables = [normalized_table(BeautifulSoup(t, 'html.parser').table) for t in source_tables
                      if normalized_table(BeautifulSoup(t, 'html.parser').table) not in final_tables]
    assert not missing_tables, missing_tables
    destination = OUT / 'final_research_report.html'; destination.write_text(str(doc))
    with tempfile.TemporaryDirectory(prefix='asl-final-report-') as profile:
        pdf = OUT / 'final_research_report.pdf'
        command = ['google-chrome', '--headless=new', '--disable-gpu', '--disable-dev-shm-usage',
                   '--no-pdf-header-footer', '--user-data-dir=' + profile,
                   '--print-to-pdf=' + str(pdf), destination.as_uri()]
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        (OUT / 'pdf_export.log').write_text(result.stdout + '\n' + result.stderr)
        assert result.returncode == 0 and pdf.exists(), 'PDF export failed'
    info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
    pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M)[1])
    receipt = {'edited_at': now, 'source_report': str(SOURCE), 'source_sha256': sha(SOURCE),
               'report': str(destination), 'pdf': str(pdf), 'html_sha256': sha(destination), 'pdf_sha256': sha(pdf),
               'pages': pages, 'figures': source_figures, 'tables': len(final_tables),
               'source_evidence_tables_preserved': len(source_tables), 'broken_local_links': bad,
               'scientific_results_changed': False, 'inference_or_device_operations': False,
               'generator': str(Path(__file__).resolve()), 'generator_sha256': sha(Path(__file__)),
               'evidence': {'summaries_sha256': sha(EXT / 'report/summaries.json'),
                            'paired_contrasts_sha256': sha(EXT / 'report/paired_contrasts.json')},
               'status': 'generated_pending_visual_review'}
    (OUT / 'report_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
