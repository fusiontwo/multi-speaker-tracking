"""Build the research decision report and preserve all historical evidence tables.

Run with host python3 (BeautifulSoup); figures are built separately with .venv.
--promote archives the previous delivery and updates only report entry points.
"""
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString
import json, re, copy, os, hashlib, subprocess, tempfile, shutil, argparse
from urllib.parse import urlparse,unquote
from datetime import datetime
from publication_tables import convert_tables, CSS as TABLE_CSS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/publication_20261118'
SOURCE=ROOT/'results/final_report_20261117/final_research_report.html'
DEST=ROOT/'보고서';CONTENT=ROOT/'scripts/publication_content.html'
MAPPING=['identity_test_robustness','heldout_identity','target_extraction_test','03_diarization','20_diarization_slices','01_libricss','neural_channels_curve','neural_phase_controls','05_spatial','06_ablation','13_temporal','07_realman','15_tracking','tracking_heatmap','16_geometry','geometry_confusion','c1_context_test','confidence_calibration','c3_quality_format','c3_format_generalization','d_test','recovery_damage_cost','common_test','18_wolf','fixed_layout_diagram','19_playback','fixed_layout_channels','saved_recording_channels','02_identity','unknown_speaker_detection','04_tse','14_tse_corrected','21_tse_factors','tse_corrected_intervals','tse_absence_scores','identity_grid','historical_tradeoff','08_text_context','09_error_detection','10_audio_language','17_format','11_fusion','12_worst_speaker']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def fragment(s):return BeautifulSoup(s,'html.parser')
CSS='''
@font-face{font-family:ReportKR;src:local("Noto Sans CJK KR"),local("Noto Sans CJK JP");font-weight:100 900}
:root{--navy:#244e69;--blue:#285f82;--teal:#2d8a78;--orange:#d88836;--ink:#20333f;--gray:#637784}
*{box-sizing:border-box}body{margin:0;background:#e9eef1;color:var(--ink);font:16px/1.85 ReportKR,"Noto Sans CJK KR","Noto Sans CJK JP",sans-serif}
main{max-width:1090px;background:#fff;margin:32px auto;padding:64px 72px;box-shadow:0 4px 35px #19344615}
h1,h2,h3,h4{line-height:1.4;word-break:keep-all}h1{font-size:46px;font-weight:700;letter-spacing:-1.6px;margin:42px 0 28px}h2{font-size:27px;border-bottom:2px solid var(--navy);padding-bottom:14px;margin:55px 0 26px;color:var(--navy)}h3{font-size:20px;margin:34px 0 14px;color:#254c64}h4{font-size:16px;margin:24px 0 12px}p{word-break:keep-all;overflow-wrap:break-word;margin:16px 0}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}b,strong{font-weight:700}
.cover{min-height:940px;position:relative;border-top:7px solid var(--navy);padding-top:28px}.cover .kicker{font-size:12px;letter-spacing:2px}.cover h1 span{color:var(--teal)}.subtitle{font-size:23px;line-height:1.7;max-width:820px;color:#526d7d}.cover-rule{height:1px;background:#cdd8e0;margin:35px 0}.cover-meta{display:grid;grid-template-columns:1fr 1fr;gap:20px;font-size:14px;color:#607784}.cover-meta b{display:block;font-size:19px;color:var(--navy)}.cover-message{padding:24px 26px;background:#f0f6f7;border-left:4px solid var(--teal);margin:32px 0}.cover-message p{margin:8px 0}.cover .scope{font-size:13px;color:#617683;margin-top:27px}
.kicker{font-size:12px;letter-spacing:1.6px;font-weight:700;color:var(--teal)}.thesis{font-size:20px;line-height:1.85}.decision{background:#f0f6f7;border-left:3px solid var(--teal);padding:19px 24px;margin:25px 0}.decision>p{margin:10px 0}.decision>b{color:var(--teal)}.lead{border-left:3px solid var(--blue);background:#f2f6f9;padding:17px 21px}.note,.source,.scope,.english{font-size:13px;color:#5e7483}.status,.pending{border-left:3px solid var(--orange);background:#faf5eb;padding:15px 20px;font-size:14px}.equation{font:16px/2.1 "Noto Sans CJK JP",sans-serif;text-align:center;border-top:1px solid #d8e2e7;border-bottom:1px solid #d8e2e7;background:#f8fafb;padding:25px 10px;margin:24px 0;overflow-wrap:anywhere}
nav{padding:10px 0 30px}nav h2{border:0;margin-top:20px}nav .toc-group{font-size:12px;letter-spacing:1.5px;color:var(--teal);margin:20px 0 8px}nav ul{padding:0;list-style:none}nav li{border-bottom:1px solid #e1e8ec;padding:4px 0;font-size:14px}nav a{display:flex;justify-content:space-between;gap:12px}.toc-number{font-variant-numeric:tabular-nums;color:#81919c;white-space:nowrap}
table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.7;margin:25px 0;table-layout:auto}th,td{padding:10px 11px;border-bottom:1px solid #dae3e8;vertical-align:top;overflow-wrap:anywhere}th{border-top:1.5px solid var(--navy);border-bottom:1px solid var(--navy);background:#edf3f6;font-weight:700;word-break:keep-all}tr:nth-child(even){background:#f8fafb}td p{margin:4px 0}.table{overflow-x:auto}.table table{margin:0}.prior th:nth-child(1){width:34%}.prior th:nth-child(2){width:27%}.prior th:nth-child(3){width:39%}.table-caption{font-size:12px;color:var(--gray);margin-bottom:-12px}.table-caption b{color:var(--navy)}
figure{margin:27px 0;padding:14px 0 15px;border-top:1px solid #d7e2e9;border-bottom:1px solid #d7e2e9}figure img{display:block;width:100%;height:auto}figcaption{font-size:13px;line-height:1.75;margin-top:11px;color:#4f6574}figcaption b{color:var(--navy)}.figure-source{font-size:11px;color:#788a96;margin-top:6px}.figure-source a{margin-right:10px}.figure-label{font-size:10px;font-weight:700;letter-spacing:.6px;display:block;margin:0 0 8px;color:var(--teal)}.figure-label.proposal{color:#ad732e}.part-divider{border-top:6px solid var(--navy);padding-top:32px;margin-top:70px}.part-divider h2{border:0;font-size:34px}.part-divider .lead{max-width:800px}.technical>h2{font-size:24px}.technical .table{margin:25px 0}.references p{font-size:13px;line-height:1.9}code,pre{font:12px/1.7 "DejaVu Sans Mono",monospace;overflow-wrap:anywhere;white-space:pre-wrap}footer{margin-top:45px;border-top:1px solid #cbd8e1;padding-top:20px;font-size:12px;color:#657b89}
@media(max-width:800px){main{margin:0;padding:25px}h1{font-size:31px}.cover{min-height:auto;padding-bottom:35px}nav a{display:block}.cover-meta{grid-template-columns:1fr}.table{overflow:auto}h2{font-size:24px}}
@page{size:A4;margin:17mm 16mm 18mm;@bottom-left{content:"ASL RESEARCH  /  결과·연구 방향 보고서";font:7.3pt "Noto Sans CJK JP",sans-serif;color:#617683}@bottom-right{content:counter(page) " / " counter(pages);font:8pt sans-serif;color:#617683}}
@page:first{@bottom-left{content:"2026.11.18  ·  저장된 실험 결과 기준"}@bottom-right{content:"RESEARCH REPORT";font-size:7pt}}
@media print{body{font-size:9.4pt;line-height:1.8;background:#fff}main{margin:0;padding:0;max-width:none;box-shadow:none}h1{font-size:31pt;margin:16mm 0 9mm}h2{font-size:17pt;margin:0 0 7mm;break-after:avoid}h3{font-size:12.4pt;margin:8mm 0 4mm;break-after:avoid}h4{font-size:10pt;break-after:avoid}p{margin:4mm 0;orphans:3;widows:3}.cover{min-height:247mm;break-after:page;padding-top:8mm}.cover .kicker{font-size:8pt}.cover .subtitle{font-size:15pt}.cover-rule{margin:10mm 0}.cover-meta{font-size:9pt;gap:6mm}.cover-meta b{font-size:13pt}.cover-message{padding:6mm 7mm;margin:10mm 0}.cover .scope{font-size:8.4pt}.cover-message p{font-size:10pt}.kicker{font-size:8pt}.thesis{font-size:12pt}.new-chapter,.technical,.part-divider{break-before:page}.new-chapter>.kicker{margin-top:0}.decision,.lead{font-size:9.3pt;padding:4.5mm 5.5mm}.note,.source,.scope,.english{font-size:8pt}.equation{font-size:8.7pt;padding:5mm 2mm}.status,.pending{font-size:8.5pt}nav{break-after:page;margin:0;padding:0}nav h2{font-size:17pt;margin-top:0}nav li{font-size:8.7pt;padding:1.2mm 0}nav .toc-group{font-size:8pt;margin:4mm 0 1mm}nav ul{margin:1mm 0}table{font-size:7.7pt;margin:6mm 0;line-height:1.65}th,td{padding:2.2mm 2.3mm}.table-caption{font-size:7.7pt}.prior{font-size:7.6pt}.table{overflow:visible}thead{display:table-header-group}tr{break-inside:avoid}figure{break-inside:avoid;padding:3mm 0;margin:6mm 0}figcaption{font-size:8pt;line-height:1.75}.figure-source{font-size:7pt}.figure-label{font-size:7pt}figure img{max-height:137mm;object-fit:contain}.part-divider{margin:0;min-height:120mm;padding-top:12mm}.part-divider h2{font-size:25pt}.technical>h2{font-size:16pt}.references p{font-size:8pt}.technical h2{break-before:auto}.table-caption,h3,h4{break-after:avoid}.references p{break-inside:avoid}a{color:inherit}footer{font-size:7.5pt}.screen-only{display:none}}
'''
CSS+='''
#management table th:nth-child(1){width:30%}#management table th:nth-child(2){width:35%}#management table th:nth-child(3){width:35%}
@media print{.cover-meta{grid-template-columns:1fr 1fr}.cover{min-height:0;break-inside:avoid}.cover h1{margin:12mm 0 8mm}.cover-message{margin:8mm 0}.cover .scope{margin-top:7mm}nav a{display:flex;justify-content:space-between}.decision{break-inside:avoid}#management table{font-size:8pt}}
'''
CSS+=TABLE_CSS
def local_rebase(soup,base,dest):
 for node in soup.find_all(['a','img']):
  key='href' if node.name=='a' else 'src'
  if not node.has_attr(key):continue
  u=urlparse(node[key])
  if u.scheme or u.netloc or not u.path:continue
  p=(base/unquote(u.path)).resolve();node[key]=os.path.relpath(p,dest)+('?#'+u.fragment if False else '#'+u.fragment if u.fragment else '')
def normalize_table(t):
 x=t.get_text(' ',strip=True);x=re.sub(r'기술자료\s*','',x);x=re.sub(r'그림\s*\d+','그림 #',x);return x
def build():
 OUT.mkdir(exist_ok=True,parents=True);original=fragment(SOURCE.read_text());old_tables=[normalize_table(t) for t in original.find_all('table')]
 assert len(original.find_all('figure'))==43
 info={r['id']:r for r in json.loads((OUT/'figures.json').read_text())};assert len(info)==48
 doc=fragment('<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>다중 화자 음성 복원 — 실험 결과와 동적 채널 선택 연구 제안</title></head><body><main></main></body></html>')
 style=doc.new_tag('style');style.string=CSS;doc.head.append(style);body=doc.main
 def add(raw):
  for c in list(fragment(raw).contents):body.append(c.extract())
 add('''<header class="cover"><p class="kicker">ACOUSTIC · SPATIAL · LINGUISTIC / RESEARCH REPORT</p><h1>다중 화자 음성 복원<br><span>실험 결과와<br>동적 채널 선택 연구 제안</span></h1><p class="subtitle">지금까지 확인한 효과와 한계,<br>선행연구와의 차이, 다음 연구의 검증 기준</p><div class="cover-rule"></div><div class="cover-meta"><div><b>2026.11.18</b>보고서 개정일<br>실험 종료 2026.11.17 03:52 KST</div><div><b>129개 회의 · 516개 구간</b>추가 회의 평가의 범위<br>별도 공개·합성·현장 진단 자료 포함</div></div><div class="cover-message"><b>핵심 권고</b><p>겹친 화자의 복구 이득과 채널 전환의 손상을 예측해,<br>정해진 연산 예산 안에서 사용할 마이크 집합을 선택한다.</p></div><p class="scope">현재 결과와 후속 연구 가설을 구분한 의사결정 보고서.<br>기존 그림 43개 전면 재제작 · 새 분석·설계 그림 5개 추가.<br>실험 근거 표 68개와 원자료·정정 이력 보존.<br>동적 채널 정책의 구현·성능 검증은 후속 과제다.</p></header>''')
 nav=doc.new_tag('nav',id='contents');body.append(nav)
 new=CONTENT.read_text()
 def figreplace(m):
  name,title,cap=m.groups();r=info[name]
  return f'<figure data-figure="{name}"><img src="figures/{name}.svg" alt="{title}"><figcaption><b>{title}</b> {cap}</figcaption></figure>'
 new=re.sub(r'\{\{FIG:([^|]+)\|([^|]+)\|([^}]+)\}\}',figreplace,new);add(new)
 add('''<div id="technical-evidence" class="part-divider"><p class="kicker">PART II · EXPERIMENTAL EVIDENCE</p><h2>실험별 상세 근거</h2><p class="lead">다음 기술자료는 앞선 실험의 설계·수치·통계·한계를 보존한 상세 기록이다. 모든 그림은 저장된 수치에서 다시 작성했다. 개발 결과와 추가 평가를 합치지 않았으며, 사람 정답이 없는 자료는 그 한계를 유지했다.</p><p>기술자료 1–10은 기존 결과의 주제별 설명, 부록 A–D는 개발 단계와 정정 이력이다. 앞의 1–6장은 이 근거에서 도출한 현재 연구 판단과 후속 설계다.</p></div>''')
 index=0
 for s in original.select('main > section'):
  s=copy.deepcopy(s);s['class']=s.get('class',[])+['technical'];local_rebase(s,SOURCE.parent,OUT)
  for t in list(s.find_all(string=True)):
   if t.parent.name in ['script','style','svg']:continue
   x=str(t);x=re.sub(r'(?<![\d.])(\d+)장',r'기술자료 \1장',x);x=re.sub(r'(?<![\d.])(\d+\.\d+)절',r'기술자료 \1절',x)
   if x!=str(t):t.replace_with(x)
  h=s.find('h2');h.string=('기술자료 '+h.get_text() if not h.get_text().startswith('부록') else h.get_text())
  for f in s.find_all('figure'):
   name=MAPPING[index];index+=1;cap=f.find('figcaption');cap=copy.deepcopy(cap);f.clear();f['data-figure']=name
   im=doc.new_tag('img',src='figures/'+name+'.svg',alt=cap.get_text(' ',strip=True));f.append(im);f.append(cap)
   if name=='tse_absence_scores':
    cap.clear();cap.append('대상 화자 유무에 따른 출력 투영 전력비의 누적 분포. 저장된 모든 유한값을 표시하며 −50 dB 미만의 꼬리도 포함한다. 원시 분포의 기술 통계이며 고정 운용 임곗값의 성능이 아니다. 대상 존재·부재 각각 200조건, 두 방법에 동일한 집계 기준 적용.')
   if name=='confidence_calibration':cap.append(' 오른쪽 패널은 작은 차이를 읽을 수 있도록 절대 WDER 막대 대신 교정 전 대비 대응 차이와 저장된 95% CI로 재표현했다.')
   if name=='01_libricss':cap.append(' 원표의 OV10/20/30/40 명칭을 연결해, 이전 도표에서 누락되어 보이던 겹침 4개 층도 모두 표시했다. 점수 원표와 전체 WER는 변경하지 않았다.')
  body.append(s)
 assert index==43
 add('''<section id="production" class="new-chapter"><h2>제작·재현 기록</h2><p>디자인 참고 자료는 사용자가 지정한 toptier_figures/figures 30개와 graphs 30개의 고유 도판이다. 동일 도판의 PDF·PNG 쌍을 각각 다른 디자인으로 세지 않았다. TimelyLLM·ARIA의 단계별 구조, RF-LEGO·MIMSID의 모듈 구분, 그래프의 정렬된 소패널·얇은 외곽선·낮은 대비 격자·직접 수치 표기를 참고했다. 원 도판이나 논문 실험 데이터를 복제하지 않았다.</p><p>이번 재개정은 도판의 영문 표기와 Nimbus Roman 서체, 인쇄 크기에 맞춘 패널과 공통 범례, 색상과 해칭을 함께 사용하는 그래프를 적용했다. 모든 표 75개는 영문·흑백 booktabs 형식으로 바꾸고, 번역 전후 셀의 대응과 LaTeX 원본을 별도로 보존했다. 본문은 한국어다. 과밀한 세로 조건 표시는 가로 비교로 바꾸고, 신뢰구간과 부재 조건의 전체 분포를 드러냈다. 모든 그림에 SVG·PDF·300 dpi PNG와 표시 좌표의 JSON을 제공한다. JSON은 도표 검증용이며 실험 원표를 대체하지 않는다.</p><p>이 판본에서 바뀐 것은 서술·디자인·표시 방식이다. 원시 음성·전사·모델 응답·기존 점수·통계 결과는 덮어쓰지 않았다. LibriCSS의 겹침 조건명 연결은 도표 표시 오류를 정정한 것이다. 원 계획 전체 완료 또는 새 동적 정책의 성능을 추가로 주장하지 않는다.</p><p><a href="figures/index.html">전체 그림·다운로드</a> · <a href="tables/index.html">전체 표·LaTeX 원본</a> · <a href="table_translation_manifest.json">표 번역 대응 기록</a> · <a href="report_receipt.json">제작 및 검증 기록</a> · <a href="source_manifest.json">입력 자료 해시 목록</a> · <a href="references/downloads.json">원문 확인 기록</a></p><pre>.venv/bin/python scripts/publication_figures.py
python3 scripts/build_publication_report.py</pre></section><footer>실험 결과와 후속 연구 가설을 구분한다. 결과의 재현 근거와 이전 판본은 프로젝트 안에 보존한다.</footer>''')
 # Every original figure reference is shifted by the five new front-matter figures.
 for s in doc.select('section.technical'):
  for t in list(s.find_all(string=True)):
   if t.parent.name=='figcaption':continue
   x=re.sub(r'그림\s*(\d+)',lambda m:'그림 '+str(int(m[1])+5),str(t))
   if x!=str(t):t.replace_with(x)
 figure_rows=[]
 for i,f in enumerate(doc.find_all('figure'),1):
  name=f['data-figure'];cap=f.figcaption
  # Strip historical figure numbers even when nested in a bold element.
  for t in list(cap.find_all(string=True)):
   x=re.sub(r'^그림\s*\d+\.\s*','',str(t))
   if x!=str(t):t.replace_with(x)
  cap.insert(0,fragment(f'<b>그림 {i}. </b>'))
  badge=doc.new_tag('span');badge['class']='figure-label'+(' proposal' if info[name]['concept'] else '')
  if name=='fixed_layout_diagram':badge.string='USER-PROVIDED SCHEMATIC · 실측 좌표 아님'
  elif info[name]['concept']:badge.string='PROPOSED METHOD · 설계 가설, 성능 결과 아님'
  elif name in ['tracking_heatmap','geometry_confusion','15_tracking','16_geometry']:badge.string='SIMULATION · 생성 좌표·음원'
  elif name in ['fixed_layout_channels','saved_recording_channels','19_playback']:badge.string='SAVED HARDWARE DIAGNOSTICS · 과거 녹음 분석'
  elif name=='18_wolf':badge.string='UNVERIFIED AUTOMATIC REFERENCE · 사람 정답 아님'
  elif f.find_parent('section',id=re.compile('appendix')):badge.string='DEVELOPMENT RESULTS · 개발 단계 결과'
  else:badge.string='EXPERIMENTAL EVIDENCE · 저장된 평가 결과'
  badge.string=badge.get_text().split(' · ')[0]
  f.insert(0,badge)
  addlinks=fragment(f'<div class="figure-source">Source files: <a href="figures/{name}.pdf">PDF</a><a href="figures/{name}.svg">SVG</a><a href="figures/{name}.png">PNG</a><a href="figures/{name}.data.json">Data</a></div>');f.append(addlinks)
  figure_rows.append({'number':i,'id':name,'caption':cap.get_text(' ',strip=True),'status':badge.get_text()})
 for i,t in enumerate(doc.find_all('table'),1):t['data-table-number']=str(i)
 actual=[normalize_table(t) for t in doc.find_all('table')];missing=[t for t in old_tables if t not in actual];assert not missing,missing[:1]
 table_stats=convert_tables(doc,OUT)
 ids=[n['id'] for n in doc.find_all(id=True)];assert len(ids)==len(set(ids))
 toc=['<h2>목차와 읽는 순서</h2><p class="note">연구 방향을 결정하려면 1–6장, 수치의 근거를 확인하려면 기술자료와 부록을 읽는다.</p><p class="toc-group">PART I · 핵심 결과와 연구 제안</p><ul>']
 for s in doc.select('section.new-chapter'):
  if s.get('id')=='production':continue
  toc.append(f'<li><a href="#{s["id"]}">{s.h2.get_text()}<span class="toc-number" data-page-for="{s["id"]}"></span></a></li>')
 toc.append('</ul><p class="toc-group">PART II · 실험별 상세 근거</p><ul>')
 for s in doc.select('section.technical'):toc.append(f'<li><a href="#{s["id"]}">{s.h2.get_text()}<span class="toc-number" data-page-for="{s["id"]}"></span></a></li>')
 toc.append('</ul><p class="note">기존 자료의 모든 그림 43개와 표 68개를 보존했다. 새로운 그림 5개와 연구 제안 표를 추가했다. 각 그림 아래에서 벡터 원본과 표시 데이터를 받을 수 있다.</p>')
 nav.append(fragment(''.join(toc)))
 # Validate local file links and anchors before export.
 broken=[]
 for n in doc.find_all(['a','img']):
  key='href' if n.name=='a' else 'src'
  if not n.has_attr(key):continue
  u=urlparse(n[key])
  if u.scheme or u.netloc:continue
  if u.path and not (OUT/unquote(u.path)).exists() and u.path not in ['report_receipt.json','source_manifest.json','figures/index.html','tables/index.html']:broken.append(n[key])
  if not u.path and u.fragment and u.fragment not in ids:broken.append(n[key])
 assert not broken,broken
 html=OUT/'final_research_report.html';html.write_text(str(doc))
 # Gallery links directly to all exports.
 gallery='<html lang="ko"><meta charset="utf-8"><title>연구 보고서 도판</title><style>body{font:15px/1.8 sans-serif;max-width:1100px;margin:40px auto}figure{margin:40px 0;border-top:1px solid #ddd;padding:20px 0}img{width:100%}a{margin-right:18px;color:#285f82}p{color:#526b7b}</style><h1>연구 보고서 도판 48개</h1><p>벡터 원본과 표시 좌표를 함께 제공한다. 실험 결과와 제안 도식은 구분한다.</p>'
 for r in figure_rows:
  name=r['id'];gallery+=f'<figure><h2>그림 {r["number"]} · {name}</h2><p>{r["status"]}</p><img loading="lazy" src="{name}.svg"><p>{r["caption"]}</p>'+''.join(f'<a href="{name}.{e}">{e.upper()}</a>' for e in ['pdf','svg','png','data.json'])+'</figure>'
 (OUT/'figures/index.html').write_text(gallery+'</html>');dump(OUT/'figure_catalog.json',figure_rows)
 table_gallery='<html lang="en"><meta charset="utf-8"><title>Research tables</title><style>'+CSS+'main{max-width:1100px}</style><main><h1>Research tables · English / booktabs</h1><p>75 tables. <a href="all_tables.tex">Complete TeX source</a> · <a href="README.txt">TeX instructions</a></p>'
 for j,t in enumerate(doc.find_all('table'),1):
  table_copy=copy.deepcopy(t);local_rebase(table_copy,OUT,OUT/'tables')
  table_gallery+=f'<h2>Table {j}</h2><p><a href="table_{j:02d}.tex">LaTeX source</a></p>'+str(table_copy).replace('href="#','href="../final_research_report.html#')
 (OUT/'tables/index.html').write_text(table_gallery+'</main></html>')
 # Stable provenance for actual source material, not just rendered screenshots.
 paths={SOURCE,CONTENT,Path(__file__),ROOT/'scripts/publication_figures.py',ROOT/'aslbench/research_charts.py',ROOT/'multispeaker_research_design_and_spatial_features.md'}
 paths.update([ROOT/'scripts/publication_design.py',ROOT/'scripts/publication_tables.py'])
 paths.update((ROOT/'scripts/publication_assets').glob('*'))
 for folder,pattern in [('results/recovery_20261116/report','*.csv'),('results/extension_20261116/report','*.csv'),('results/extension_20261116/report','*.json'),('results/offline_completion_20261116/statistics','*.*'),('results/completion_20261116/guide_slices','summary.json'),('results/completion_20261116/report','wolf_audio_provisional.csv'),('results/extension_20261116/speaker_confidence','reliability.json')]:
  paths.update((ROOT/folder).glob(pattern))
 for f in ['tracking','geometry_simulation','tse_amplitude_correction','fixed_layout_features']:
  paths.update((ROOT/'results/completion_20261116'/f).glob('*/result.json'))
 paths.update((ROOT/'results/completion_20261116/geometry_simulation').glob('*/trajectories.npz'))
 paths.update((ROOT/'results/offline_completion_20261116/saved_recording_features').glob('device_*/result.json'))
 paths.add(ROOT/'results/completion_20261116/empirical_output_gate/result.json')
 paths.add(ROOT/'results/completion_20261116/tse_amplitude_correction/summary.json')
 refs=[]
 for d in ['figures','graphs']:
  for p in sorted((Path('/home/yereum/proj/toptier_figures')/d).glob('*.png')):refs.append({'path':str(p),'sha256':sha(p)})
 dump(OUT/'design_references.json',{'unique_designs_reviewed':len(refs),'method':'All 60 PNG designs reviewed in six contact sheets; selected originals inspected. Principles reused, no assets or experimental data copied.','files':refs})
 manifest=[{'path':os.path.relpath(p,ROOT),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(paths) if p.is_file()]
 dump(OUT/'source_manifest.json',manifest)
 receipt={'status':'generated_pending_visual_review','edition':'2026-11-18','source_report':str(SOURCE),'source_report_sha256':sha(SOURCE),'original_figures_redrawn':43,'new_figures':5,'figures':len(figure_rows),'tables':len(actual),'historical_tables_preserved':len(old_tables),'source_files_hashed':len(manifest),'broken_local_links':broken,'scientific_scores_changed':False,'model_inference_performed':False,'audio_device_access':False,'display_corrections':['LibriCSS OV10/20/30/40 category lookup repaired; totals unchanged','Target-absence score plot shows full finite-value CDF instead of truncated histogram','Confidence plot uses paired WDER differences with saved confidence intervals'],'new_research_status':'proposal_not_implemented_or_validated','figure_formats':['SVG','PDF','PNG 300 dpi','data JSON']}
 receipt.update(visual_edition='2026-11-18-v2',figure_language='English',table_language='English',body_language='Korean',table_style='Monochrome booktabs',scientific_font='Nimbus Roman (Times-compatible)',table_translation=table_stats)
 dump(OUT/'report_receipt.json',receipt)
 export_pdf(html,OUT/'final_research_report.pdf')
 # Add real page numbers to the HTML contents, then export the same layout again.
 from pypdf import PdfReader
 pages=PdfReader(OUT/'final_research_report.pdf').pages
 for node in doc.select('[data-page-for]'):
  target=doc.find(id=node['data-page-for']);title=re.sub(r'\s+','',target.h2.get_text())
  for i,page in enumerate(pages):
   if i<2:continue
   text=re.sub(r'\s+','',page.extract_text() or '')
   if '목차와읽는순서' in text:continue
   if title in text:node.string=str(i+1);break
 html.write_text(str(doc));export_pdf(html,OUT/'final_research_report.pdf')
 receipt.update(pages=len(PdfReader(OUT/'final_research_report.pdf').pages),html_sha256=sha(html),pdf_sha256=sha(OUT/'final_research_report.pdf'))
 dump(OUT/'report_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
def export_pdf(src,pdf):
 with tempfile.TemporaryDirectory(prefix='asl-publication-') as profile:
  r=subprocess.run(['google-chrome','--headless=new','--disable-gpu','--disable-dev-shm-usage','--no-pdf-header-footer','--allow-file-access-from-files','--user-data-dir='+profile,'--print-to-pdf='+str(pdf),src.as_uri()],capture_output=True,text=True,timeout=90)
  (OUT/'pdf_export.log').write_text(r.stdout+'\n'+r.stderr);assert r.returncode==0 and pdf.exists()
def promote():
 receipt=json.loads((OUT/'report_receipt.json').read_text());assert receipt['status']=='visual_and_data_review_passed','Review before promoting'
 archive=DEST/'이전기록/20261117_최종보고서.pdf';old=DEST/'연구결과_최종보고서.pdf'
 if not archive.exists():
  shutil.copy2(old,archive)
  previous=json.loads((ROOT/'results/final_report_20261117/report_receipt.json').read_text())
  assert sha(archive)==previous['pdf_sha256']
  link=ROOT/'results/final_report_20261117/final_research_report.pdf';assert link.is_symlink();link.unlink();link.symlink_to(os.path.relpath(archive,link.parent))
 shutil.copy2(OUT/'final_research_report.pdf',old)
 doc=fragment((OUT/'final_research_report.html').read_text());local_rebase(doc,OUT,DEST);(DEST/'연구결과_최종보고서.html').write_text(str(doc))
 (DEST/'연구결과_상세보고서.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=연구결과_최종보고서.html"><a href="연구결과_최종보고서.html">최종 보고서</a></html>')
 (DEST/'그림_전체보기.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=../results/publication_20261118/figures/index.html"><a href="../results/publication_20261118/figures/index.html">전체 그림</a></html>')
 index=fragment((DEST/'index.html').read_text());main=index.select_one('.main');main.clear();main.append(fragment(f'<strong>2026-11-18 최종 개정본</strong><p><a href="연구결과_최종보고서.pdf">최종 보고서 PDF</a> · <a href="연구결과_최종보고서.html">최종 보고서 HTML</a> · <a href="그림_전체보기.html">그림 원본 48개</a></p><p>{receipt["pages"]}쪽 · 그림 48개 · 표 {receipt["tables"]}개. 앞의 1–6장은 핵심 인사이트·선행연구 차별점·동적 채널 선택 연구 제안, 뒤의 기술자료·부록은 실험 근거입니다. 기존 그림 43개를 다시 그렸고 실험 표 68개를 보존했습니다.</p>'))
 if not index.find('a',href='이전기록/20261117_최종보고서.pdf'):
  li=index.new_tag('li');li.append(fragment('<a href="이전기록/20261117_최종보고서.pdf">이전 2026-11-17 최종 편집본 — 70쪽</a>'));index.ul.insert(0,li)
 (DEST/'index.html').write_text(str(index))
 readme=ROOT/'README.md';text=readme.read_text();start=text.index('**최종 보고서:');end=text.index('\n\n',start)
 text=text[:start]+f'**최종 보고서: [PDF](보고서/연구결과_최종보고서.pdf) · [HTML](보고서/연구결과_최종보고서.html) · [전체 그림 원본](보고서/그림_전체보기.html)**. 2026-11-18 전면 개정본은 **{receipt["pages"]}쪽, 그림 48개, 표 {receipt["tables"]}개**다. 지정한 논문 도판 60개를 참고해 기존 그림 43개를 원자료에서 다시 그리고, 핵심 비교·제안 구조 그림 5개를 추가했다. 핵심 인사이트, 선행연구 12건과의 차이, 화자별 복구·전환 손상을 고려한 동적 채널 선택의 구체적 연구 가설과 검증 기준을 앞부분에 정리했다. 실험 근거 표 68개와 원자료는 보존했다. 동적 정책은 후속 제안이며 구현·검증 완료로 표시하지 않는다. [제작·검증 기록](results/publication_20261118/report_receipt.json), [이전 70쪽 판본](보고서/이전기록/20261117_최종보고서.pdf)을 참조한다.'+text[end:]
 text=text.replace('최종 보고서 9장','최종 보고서 6장 및 기술자료 9장');readme.write_text(text)
 receipt['delivery']={'pdf':str(old),'html':str(DEST/'연구결과_최종보고서.html'),'previous_pdf':str(archive),'pdf_sha256':sha(old),'html_sha256':sha(DEST/'연구결과_최종보고서.html')};dump(OUT/'report_receipt.json',receipt)
 print('PROMOTED',old)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--promote',action='store_true');args=p.parse_args()
 if args.promote:promote()
 else:build()
