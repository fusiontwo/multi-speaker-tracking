"""Shared vector report layout for the retained per-model reproduction reports."""
from pathlib import Path
import re,html,os
import pymupdf
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Flowable,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/truetype/dejavu/'
pdfmetrics.registerFont(TTFont('DejaVu',FONT+'DejaVuSans.ttf'));pdfmetrics.registerFont(TTFont('DejaVu-Bold',FONT+'DejaVuSans-Bold.ttf'))
pdfmetrics.registerFontFamily('DejaVu',normal='DejaVu',bold='DejaVu-Bold',italic='DejaVu',boldItalic='DejaVu-Bold')
styles=getSampleStyleSheet()
for name in ['Normal','Title','Heading1','Heading2','Heading3']:
 styles[name].fontName='DejaVu';styles[name].textColor=colors.HexColor('#172B3A')
for name in ['Title','Heading1','Heading2','Heading3']:
 styles[name].keepWithNext=True
styles['Normal'].fontSize=9;styles['Normal'].leading=12;styles['Normal'].spaceAfter=5
styles['Title'].fontSize=23;styles['Title'].leading=28;styles['Title'].spaceAfter=20
styles['Heading1'].fontSize=14;styles['Heading1'].leading=18;styles['Heading1'].spaceBefore=13
styles['Heading2'].fontSize=11;styles['Heading2'].leading=15;styles['Heading2'].spaceBefore=10
styles.add(ParagraphStyle('Cell',fontName='DejaVu',fontSize=7,leading=10,textColor=colors.HexColor('#172B3A')))
styles.add(ParagraphStyle('CaptionSmall',fontName='DejaVu',fontSize=7.5,leading=10,textColor=colors.HexColor('#455A64'),spaceAfter=12))
def markup(s):
 s=html.escape(str(s));s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s);return s

class VectorFigure(Flowable):
 def __init__(self,path,placements):
  super().__init__()
  self.path=path
  self.placements=placements
  self.hAlign='CENTER'
  with pymupdf.open(path) as src:
   w,h=src[0].rect.width,src[0].rect.height
  factor=min(493/w,280/h)
  self.width,self.height=w*factor,h*factor
 def draw(self):
  x,y=self.canv.absolutePosition(0,0)
  self.placements.append((self.canv.getPageNumber()-1,self.path,x,y,self.width,self.height))

class Report:
 def __init__(self,name,title,stable_output=False):self.name=name;self.stable_output=stable_output;self.flow=[];self.md=[];self.placements=[];self.title=title;self.h(title,0)
 def h(self,text,level=1):self.md.append('#'*(level+1)+' '+text+'\n');self.flow.append(Paragraph(markup(text),styles['Title' if level==0 else 'Heading'+str(min(level,3))]))
 def p(self,text):self.md.append(text+'\n');self.flow.append(Paragraph(markup(text),styles['Normal']))
 def table(self,headers,rows,widths=None):
  self.md+=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
  self.md+=['| '+' | '.join(str(v) for v in row)+' |' for row in rows];self.md.append('')
  data=[[Paragraph(markup(x),styles['Cell']) for x in row] for row in [headers]+rows]
  table=Table(data,colWidths=widths or [493/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
  table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8F0F5')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#607D8B')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F7F9FA')]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#90A4AE'))]));self.flow.extend([KeepTogether([table]) if len(rows)<=6 else table,Spacer(1,10)])
 def fig(self,name):
  p=ROOT/'results/figures'/f'{name}.pdf';caption=p.with_suffix('.caption.txt').read_text().strip()
  img=VectorFigure(p,self.placements)
  group=[img,Paragraph(markup(caption),styles['CaptionSmall'])]
  # Keep a section heading with its first figure instead of stranding it on
  # the preceding page. Paragraph keepWithNext does not span nested groups.
  if self.flow and isinstance(self.flow[-1],Paragraph) and self.flow[-1].style.name.startswith('Heading'):
   group.insert(0,self.flow.pop())
  self.flow.append(KeepTogether(group));self.md+= [f'![{name}](../figures/{name}.png)\n',caption+'\n']
 def finish(self):
  out=ROOT/'results/observations';out.mkdir(exist_ok=True)
  text_tmp=out/(self.name+'.md.tmp')
  pdf_tmp=out/(self.name+'.pdf.tmp')
  text_tmp.write_text('\n'.join(self.md))
  def footer(canvas,doc):
   canvas.setFont('DejaVu',7);canvas.setFillColor(colors.HexColor('#607D8B'));canvas.drawString(51,27,'Multi-speaker baseline audit · measured diagnostics and limits');canvas.drawRightString(544,27,str(doc.page))
  doc=SimpleDocTemplate(str(pdf_tmp),pagesize=(595,842),rightMargin=51,leftMargin=51,topMargin=45,bottomMargin=45,title=self.title,author='Baseline research workspace',invariant=True if self.stable_output else None)
  doc.build(self.flow,onFirstPage=footer,onLaterPages=footer)
  merged=pdf_tmp.with_suffix('.vector.tmp')
  from contextlib import ExitStack
  with pymupdf.open(pdf_tmp) as output,ExitStack() as sources:
   handles={}
   for page,path,x,y,w,h in self.placements:
    if path not in handles:handles[path]=sources.enter_context(pymupdf.open(path))
    sheet=output[page]
    top=sheet.rect.height-y-h
    sheet.show_pdf_page(pymupdf.Rect(x,top,x+w,top+h),handles[path],0)
   output.save(merged,garbage=3,deflate=True,no_new_id=self.stable_output)
  merged.replace(pdf_tmp)
  for path in (pdf_tmp,text_tmp):
   with path.open('rb') as stream:os.fsync(stream.fileno())
   path.replace(path.with_suffix(''))
