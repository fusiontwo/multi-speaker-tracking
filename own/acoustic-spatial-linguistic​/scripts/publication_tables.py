"""English booktabs-style tables, with auditable translations and TeX sources."""
from pathlib import Path
import json,re,html,hashlib
ROOT=Path(__file__).resolve().parents[1]
TRANSLATIONS=json.loads((ROOT/'scripts/publication_assets/table_translations.json').read_text())
CSS=r'''
/* Academic typography: Times-compatible Roman for English scientific material. */
@font-face{font-family:PaperRoman;src:local("Nimbus Roman");font-weight:400}
@font-face{font-family:PaperRoman;src:local("Nimbus Roman Bold");font-weight:700}
body{font-family:"Noto Serif CJK KR","Noto Serif CJK JP",serif}
table{font-family:PaperRoman,"Times New Roman","Liberation Serif",serif;color:#000;background:white;font-size:15px;line-height:1.45;border-top:1.4px solid #000;border-bottom:1.4px solid #000;font-variant-numeric:lining-nums tabular-nums;table-layout:fixed;max-width:100%}
table th,table td{border:0;background:white!important;padding:8px 9px;color:#000;overflow-wrap:normal;word-break:normal;hyphens:auto}
table th{border-top:0;border-bottom:.7px solid #000;font-weight:700;line-height:1.25;text-align:left}
table tr,table tr:nth-child(even){background:white!important}
table td.num{text-align:right;white-space:normal;overflow-wrap:normal}table th.num{text-align:right;white-space:normal;overflow-wrap:anywhere}
table td{overflow-wrap:anywhere}
table p{margin:0}table a{color:#000;text-decoration:none}table code{font-size:.88em;word-break:break-all}
table td:first-child{font-weight:400}.table-caption{font-family:PaperRoman,"Times New Roman",serif;color:#000;font-size:14px;margin-bottom:5px}.table-caption b{color:#000}
@media print{table,.prior,#management table{font-size:9pt;line-height:1.36;margin:4mm 0 5mm;border-top:.9pt solid #000;border-bottom:.9pt solid #000}table th,table td{padding:1.7mm 1.6mm}table th{border-bottom:.5pt solid #000}table.dense{font-size:8.1pt}table.dense th,table.dense td{padding:1.5mm 1mm}.table-caption{font-size:8.5pt;margin:4mm 0 1mm}.technical .table{margin:4mm 0}figure img{max-height:142mm}.figure-label{font-family:PaperRoman,"Times New Roman",serif;letter-spacing:.25px}.figure-source{font-family:PaperRoman,"Times New Roman",serif}}
@media print{#fusion,#statistics,#field,#limitations{break-before:auto;margin-top:10mm}}
'''

def tex_escape(s):
 # XeLaTeX + fontspec supports Unicode, including arrows and inequality signs.
 repl={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
 return ''.join(repl.get(c,c) for c in s)

def convert_tables(doc,out):
 dest=out/'tables';dest.mkdir(exist_ok=True)
 translations=[];inventory=[];unmapped=set();sources=[]
 for index,t in enumerate(doc.find_all('table'),1):
  ncols=max(len(r.find_all(['td','th'],recursive=False)) for r in t.find_all('tr'))
  if ncols>=7:t['class']=t.get('class',[])+['dense']
  for j,c in enumerate(t.find_all(['th','td'])):
   before=c.get_text(' ',strip=True)
   if not re.search('[가-힣]',before):continue
   after=TRANSLATIONS.get(before)
   if after is None:unmapped.add(before);continue
   # Store original markup as well as text, so citations and source wording remain reviewable.
   old_html=str(c);links={a.get_text(' ',strip=True):a.get('href') for a in c.find_all('a')}
   c.clear();pieces=re.split(r'(\[R\d+\])',after)
   for p in pieces:
    if p in links:
     a=doc.new_tag('a',href=links[p]);a.string=p;c.append(a)
    else:c.append(p)
   translations.append({'table':index,'cell':j,'source':before,'english':after,'source_html':old_html})
  rows=[r.find_all(['td','th'],recursive=False) for r in t.find_all('tr')]
  numeric=[]
  for col in range(ncols):
   vals=[r[col].get_text(' ',strip=True) for r in rows[1:] if col<len(r)]
   isnum=bool(vals) and sum(bool(re.fullmatch(r'[\d\s.,+−\-–—%°/()\[\]:±×eE]+|N/?A|None|nan',v)) for v in vals)/len(vals)>.8
   numeric.append(isnum)
   if isnum:
    for r in rows:
     if col<len(r):r[col]['class']=r[col].get('class',[])+['num']
  texts=[[c.get_text(' ',strip=True) for c in r] for r in rows]
  if ncols>=4:
   weights=[]
   for j,num in enumerate(numeric):
    lens=[len(r[j]) for r in texts[1:] if j<len(r)]
    weights.append(max(6,min(22,max(lens,default=6))) if num else max(12,min(22,.32*npct(lens))))
   group=doc.new_tag('colgroup')
   for w in weights:
    col=doc.new_tag('col');col['style']=f'width:{100*w/sum(weights):.3f}%';group.append(col)
   t.insert(0,group)
  # Fixed-width paragraph columns for prose; aligned numerics for data tables.
  if sum(numeric)>=ncols-2:
   widths=[min(.36,1/ncols+.12) if j==0 else 1/ncols for j in range(ncols)]
  else:
   raw=[max(12,npct([len(r[j]) for r in texts if j<len(r)])) for j in range(ncols)]
   widths=[max(.14,min(.48,x/sum(raw))) for x in raw]
  s=sum(widths);widths=[.91*w/s for w in widths]
  spec='@{}'+''.join(f'>{{\\{"raggedleft" if num else "raggedright"}\\arraybackslash}}p{{\\dimexpr {w/sum(widths):.5f}\\linewidth-2\\tabcolsep\\relax}}' for num,w in zip(numeric,widths))+'@{}'
  header=' & '.join(r'\textbf{'+tex_escape(x)+'}' for x in texts[0])+r' \\'
  data='\n'.join(' & '.join(tex_escape(x) for x in r)+r' \\' for r in texts[1:])
  code=f'% Table {index:02d}; English translation of the preserved research table.\n\\begingroup\n\\small\n\\setlength{{\\tabcolsep}}{{4pt}}\n\\renewcommand{{\\arraystretch}}{{1.15}}\n\\begin{{longtable}}{{{spec}}}\n\\toprule\n{header}\n\\midrule\n\\endfirsthead\n\\toprule\n{header}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n{data}\n\\end{{longtable}}\n\\endgroup\n'
  name=f'table_{index:02d}.tex';(dest/name).write_text(code);sources.append(name)
  inventory.append({'number':index,'rows':len(texts)-1,'columns':ncols,'tex':name,'text':texts})
 if unmapped:
  (out/'untranslated_table_cells.json').write_text(json.dumps(sorted(unmapped),ensure_ascii=False,indent=2));raise ValueError(f'{len(unmapped)} untranslated table cells; see untranslated_table_cells.json')
 (out/'table_translation_manifest.json').write_text(json.dumps(translations,ensure_ascii=False,indent=2)+'\n')
 (out/'tables.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n')
 preamble=r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,booktabs,array,longtable,caption}
\setmainfont{Nimbus Roman}
\usepackage{newunicodechar}
\newunicodechar{₀}{\textsubscript{0}}
\newunicodechar{₁}{\textsubscript{1}}
\newunicodechar{ₘ}{\textsubscript{m}}
\newunicodechar{ᴴ}{\textsuperscript{H}}
\newunicodechar{ε}{\ensuremath{\varepsilon}}
\newunicodechar{π}{\ensuremath{\pi}}
\newunicodechar{≥}{\ensuremath{\geq}}
\newunicodechar{≤}{\ensuremath{\leq}}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{×}{\ensuremath{\times}}
\newunicodechar{−}{\ensuremath{-}}
\begin{document}
'''
 (dest/'all_tables.tex').write_text(preamble+'\n'.join(f'\\input{{{p}}}\n\\clearpage' for p in sources)+'\n\\end{document}\n')
 (dest/'README.txt').write_text('All 75 report tables, translated into English.\nBlack-and-white booktabs formatting; no vertical rules or shaded rows.\nThe report HTML/PDF is the verified rendering. TeX compilation was not run in this environment.\nIndividual .tex files use longtable with repeated headers and fixed-width paragraph columns.\nTo compile the TeX bundle: xelatex all_tables.tex (TeX Live with booktabs, fontspec, newunicodechar).\nNimbus Roman is a Times-compatible TeX font.\nFor a journal template, reuse the contents with its specified fonts and table environment.\n')
 return {'tables':len(inventory),'translated_cells':len(translations),'unique_translations':len({r['source'] for r in translations}),'tex_sources':len(sources)}

def npct(a):
 a=sorted(a);return a[int((len(a)-1)*.75)] if a else 12
