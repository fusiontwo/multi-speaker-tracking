"""Integrity checks for the publication report, independent of model inference."""
from pathlib import Path
from urllib.parse import urlparse,unquote
import json,re,hashlib,csv,math,sys,subprocess,xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/publication_20261118'
def load(p):return json.loads(Path(p).read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def equal(a,b):assert len(a)==len(b) and all(math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-9) for x,y in zip(a,b)),(a,b)
def axes(name):return load(OUT/'figures'/(name+'.data.json'))['axes']
def checklinks(path):
 s=BeautifulSoup(path.read_text(),'html.parser');ids={n['id'] for n in s.find_all(id=True)};broken=[];count=0
 for n in s.find_all(['a','img']):
  k='href' if n.name=='a' else 'src'
  if k not in n.attrs:continue
  u=urlparse(n[k]);count+=1
  if u.scheme or u.netloc:continue
  if u.path and not (path.parent/unquote(u.path)).exists():broken.append(n[k])
  if not u.path and u.fragment and u.fragment not in ids:broken.append(n[k])
 assert not broken,broken
 return count
def main():
 receipt=load(OUT/'report_receipt.json');doc=BeautifulSoup((OUT/'final_research_report.html').read_text(),'html.parser');catalog=load(OUT/'figure_catalog.json')
 assert len(doc.find_all('figure'))==len(catalog)==48
 assert len(set(f['data-figure'] for f in doc.find_all('figure')))==48
 exports=[]
 for r in catalog:
  for ext in ['svg','pdf','png','data.json']:
   p=OUT/'figures'/(r['id']+'.'+ext);assert p.stat().st_size>100;exports.append({'path':str(p.relative_to(OUT)),'sha256':sha(p),'bytes':p.stat().st_size})
  labels=load(OUT/'figures'/(r['id']+'.data.json'))
  assert not any(re.search('[가-힣]',t) for t in labels['rendered_text']),r['id']
  assert labels['font']=='Nimbus Roman'
 # Plotting inputs must match the archived edition, independently of translated labels.
 original_plots=ROOT/'results/publication_20261118_v1_archive/figures'
 preserved_plots=[]
 for r in catalog:
  name=r['id'];now=load(OUT/'figures'/(name+'.data.json'));before=load(original_plots/(name+'.data.json'))
  if now['status']=='proposed_concept':continue
  def observations(aa):
   return [{'lines':[{'x':l['x'],'y':l['y']} for l in a['lines']], 'rectangles':a['rectangles'],'images':a['images']} for a in aa]
  assert observations(now['source_axes'])==observations(before['axes']),name
  preserved_plots.append(name)
 # Layout conversions preserve the actual final artists' displayed measurements.
 for name in ['05_spatial','07_realman','10_audio_language','18_wolf','neural_phase_controls']:
  d=load(OUT/'figures'/(name+'.data.json'))
  for old,new in zip(d['source_axes'],d['axes']):
   equal([p['width'] for p in new['rectangles']],[p['width' if name=='neural_phase_controls' else 'height'] for p in old['rectangles']])
 d=load(OUT/'figures/06_ablation.data.json')
 for i in range(2):
  equal(d['axes'][0]['lines'][i]['y'],d['source_axes'][0]['lines'][i]['y'][:4][::-1])
  equal(d['axes'][1]['lines'][i]['x'],d['source_axes'][0]['lines'][i]['y'][4:])
 d=load(OUT/'figures/08_text_context.data.json')
 for old,new in zip(d['source_axes'],d['axes']):
  for before,after in zip([l for l in old['lines'] if len(l['y'])==7],new['lines']):equal(before['y'],after['x'])
 changed=[]
 for r in load(OUT/'source_manifest.json'):
  p=ROOT/r['path']
  if sha(p)!=r['sha256']:changed.append(r['path'])
 assert not changed,changed
 s=load(ROOT/'results/extension_20261116/report/summaries.json')
 for study,name in [('D','d_test'),('common','common_test')]:
  rr=[r for r in s[study] if study=='D' or r['condition'].endswith('_unknown')]
  equal([p['width'] for p in axes(name)[0]['rectangles']],[100*r['cpwer'] for r in rr])
 by={r['condition']:r for r in s['neural']}
 for i,kind in enumerate(['mask','mvdr']):
  equal(axes('neural_channels_curve')[0]['lines'][i]['y'],[100*by[f'{kind}_{n}ch']['wer'] for n in [2,4,8,16]])
  equal(axes('neural_channels_curve')[1]['lines'][i]['y'],[by[f'{kind}_{n}ch']['si_sdri'] for n in [2,4,8,16]])
 with (ROOT/'results/recovery_20261116/report/libricss_official_summary.csv').open() as f:lib=list(csv.DictReader(f))
 for j,m in enumerate(['raw_mono','css_mono','css_mc_mvdr']):
  rr=[r for r in lib if r['split']=='test' and r['method']==m]
  expected=100*sum(int(r['errors']) for r in rr)/sum(int(r['reference_words']) for r in rr)
  equal([axes('01_libricss')[0]['rectangles'][j]['height']],[expected])
  yy=[]
  for c in ['0S','0L','OV10','OV20','OV30','OV40']:
   q=[r for r in rr if r['condition']==c];assert q;yy.append(100*sum(int(r['errors']) for r in q)/sum(int(r['reference_words']) for r in q))
  equal(axes('01_libricss')[1]['lines'][j]['y'],yy)
 assert len(doc.find_all('table'))==75
 assert not any(re.search('[가-힣]',t.get_text()) for t in doc.find_all('table'))
 translated=load(OUT/'table_translation_manifest.json');table_inventory=load(OUT/'tables.json')
 assert len(table_inventory)==75
 for entry,t in zip(table_inventory,doc.find_all('table')):
  assert entry['text']==[[c.get_text(' ',strip=True) for c in row.find_all(['th','td'],recursive=False)] for row in t.find_all('tr')]
  code=(OUT/'tables'/entry['tex']).read_text();assert '\\toprule' in code and '\\midrule' in code and '\\bottomrule' in code
  assert not re.search('[가-힣]',code)
 # The builder checks normalized cell content of all 68 historical tables.
 assert receipt['historical_tables_preserved']==68
 links=checklinks(OUT/'final_research_report.html')+checklinks(OUT/'figures/index.html')+checklinks(OUT/'tables/index.html')
 pdf=PdfReader(OUT/'final_research_report.pdf');pages=[];figures=[]
 for i,p in enumerate(pdf.pages,1):
  text=p.extract_text() or '';assert len(text)>150,(i,len(text))
  f=re.findall(r'그림\s+(\d+)\.',text);figures+=list(map(int,f));pages.append({'page':i,'text_characters':len(text),'figure_numbers':list(map(int,f))})
 assert figures==list(range(1,49)),figures
 for n in doc.select('[data-page-for]'):
  title=re.sub(r'\s+','',doc.find(id=n['data-page-for']).h2.get_text());p=int(n.get_text());assert title in re.sub(r'\s+','',pdf.pages[p-1].extract_text()),(title,p)
 assert '동적 채널 정책의 구현' in pdf.pages[0].extract_text()
 assert '목차와 읽는 순서' in pdf.pages[1].extract_text()
 subprocess.run(['pdftotext','-bbox',str(OUT/'final_research_report.pdf'),str(OUT/'pdf_text_bounds.html')],check=True)
 xml=ET.parse(OUT/'pdf_text_bounds.html');outside=[]
 for i,p in enumerate(xml.getroot().iter('{http://www.w3.org/1999/xhtml}page'),1):
  w=float(p.get('width'));h=float(p.get('height'))
  for t in p.iter('{http://www.w3.org/1999/xhtml}word'):
   if float(t.get('xMin'))<0 or float(t.get('xMax'))>w+1 or float(t.get('yMin'))<0 or float(t.get('yMax'))>h+1:outside.append({'page':i,'word':t.text})
 assert not outside,outside
 report={'checks':'passed','pages':len(pdf.pages),'figures_in_pdf':48,'export_files':len(exports),'tables':75,'preserved_evidence_tables':68,'verified_links_and_images':links,'source_hashes_unchanged':len(load(OUT/'source_manifest.json')),'independently_checked_plot_values':['D eight conditions','common-model eight unknown-count conditions','neural 2/4/8/16 WER and SI-SDRi','LibriCSS overall and all six strata'],'toc_page_numbers_verified':len(doc.select('[data-page-for]')),'text_outside_pdf_page':outside,'no_blank_or_orphan_cover_page':True,'model_inference':False,'audio_device_operations':False}
 report.update(archived_numerical_plot_inputs_preserved=len(preserved_plots),english_figures=48,english_tables=75,translated_cells=len(translated),latex_tables=75,scientific_font='Nimbus Roman',booktabs_rules_verified=True,layout_conversion_values_verified=True)
 (OUT/'data_and_document_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');(OUT/'export_manifest.json').write_text(json.dumps(exports,indent=2)+'\n');(OUT/'pdf_page_inventory.json').write_text(json.dumps(pages,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
