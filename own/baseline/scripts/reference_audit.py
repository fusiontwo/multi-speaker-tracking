from pathlib import Path
import csv,json,hashlib
from PIL import Image
import pymupdf
root=Path('/home/yereum/proj/toptier_figures')
notes={
'TimelyLLM':'Aligned timelines and shared categorical encodings; grouped bars and marker lines; compact shared legends; sparse horizontal grids.',
'Vec-LUT':'Comparative matrix/flow layouts; shared-axis small multiples; hatching and numeric bar labels; dashed reference baselines; explicit throughput units.',
'ARIA':'Time-aligned device traces; paired quality/latency panels; stacked compute decomposition; selective annotations instead of dense legends.',
'SynCheck':'CDFs expose distributions; paired scenario panels share scales; hatching supports grayscale; architecture panels maintain consistent module colors.',
'AutoDroid-V2':'Stepwise execution diagrams; aligned latency and benefit panels; descriptive callouts; careful white space for workflow arrows.',
'RF-LEGO':'Aligned sensor/GT traces; group comparisons and CDFs; explicit signal-processing blocks; consistent measured-versus-predicted color roles.',
'TAP3D':'Resolution-versus-cost panels with log axes where appropriate; marker and color redundancy; stacked latency; multimodal qualitative panels.',
'Aurchestra':'Source-count scaling panels; latency CDFs; grouped quality measures; waveform/spectrum relationships; multi-panel architecture/evaluation consistency.',
'MIMSID':'Dashed method-specific CDF lines and grouped error bars; forward/backward flow diagrams; clear axis units and sparse grid.'}
rows=[]
for r in csv.DictReader((root/'sources.csv').open(encoding='utf-8-sig')):
 p=root/r['png'];im=Image.open(p);q=root/r['pdf']
 rows.append(dict(id=r['id'],paper=r['paper'],description=r['description'],png=str(p),pdf=str(q),width=im.width,height=im.height,dpi=im.info.get('dpi'),png_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pdf_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),review='visually inspected in corresponding contact sheet; G08 also opened at full resolution',design_notes=notes[r['paper']]))
Path('results/reference_review').mkdir(exist_ok=True)
Path('results/reference_review/figure_audit.json').write_text(json.dumps(rows,indent=2))
with Path('results/reference_review/figure_audit.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
all_files=[str(p) for p in root.rglob('*') if p.is_file() and p.suffix.lower() in {'.pdf','.png','.jpg','.jpeg','.svg'}]
Path('results/reference_review/all_visual_files.json').write_text(json.dumps(all_files,indent=2))
print('Unique catalogued figures',len(rows),'all visual files (including tooling/source PDFs)',len(all_files))
papers=[]
for p in sorted((root/'papers').glob('*.pdf')):
 doc=pymupdf.open(p)
 papers.append(dict(paper=p.stem,path=str(p),pages=len(doc),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
  contact_sheet=str(Path('results/reference_review/paper_contacts')/(p.stem+'.jpg')),
  review='All pages visually inspected in rendered contact sheet; layout-level inspection, not native-resolution text/axis audit',
  design_notes=notes[p.stem]))
Path('results/reference_review/source_paper_audit.json').write_text(json.dumps(papers,indent=2))
print('Additional source-paper page layouts visually reviewed:',sum(p['pages'] for p in papers),'pages across',len(papers),'PDFs')
