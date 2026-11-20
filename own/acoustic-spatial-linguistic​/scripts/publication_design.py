"""Publication-sized, English scientific graphics; no experiment execution.

Nimbus Roman is the Times-compatible face used by TeX distributions. The
schematics are conceptual and never encode fabricated performance measurements.
"""
from pathlib import Path
import json,re,html,textwrap
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, FancyBboxPatch, Arc
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator, FixedLocator, NullLocator
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'scripts/publication_assets'
TRANSLATIONS=json.loads((ASSETS/'table_translations.json').read_text())
TRANSLATIONS.update(json.loads((ASSETS/'figure_translations.json').read_text()))
TRANSLATIONS['공간 처리 → ALM']='Beamformed → ALM'
for _k,_v in list(TRANSLATIONS.items()):
 TRANSLATIONS[_k]=_v.replace('±2 utterances','2 neighbors').replace('±5 utterances','5 neighbors')
BLUE='#2878A5';ORANGE='#D9822B';TEAL='#2C8B72';PURPLE='#8B6BA8';RED='#B84A48';GRAY='#6B747C';INK='#20252A';PALE='#EDF1F4'
COLORS=[BLUE,ORANGE,TEAL,PURPLE,RED,'#8DA6B8','#595F65','#B29A58']
CONDITIONS=['None','A','S','L','A+S','A+L','S+L','A+S+L']
CONDITION_COLORS=dict(zip(CONDITIONS,[GRAY,BLUE,'#6CAAC4',PURPLE,TEAL,'#B29A58','#595F65',ORANGE]))
HATCHES=['///','\\\\','..','xx','','--','++','oo']
FONT='Nimbus Roman'
UNTRANSLATED=set()

def en(s):
 s=html.unescape(str(s))
 if not re.search('[가-힣]',s):return s
 if s in TRANSLATIONS:return TRANSLATIONS[s]
 if '\n' in s:return '\n'.join(en(x) for x in s.split('\n'))
 m=re.match(r'^\([a-z]\) (.*)',s)
 if m:return en(m[1])
 s=s.replace('SIR (dB) =','SIR =')
 if re.search('[가-힣]',s):UNTRANSLATED.add(s)
 return s

def paper_style():
 mpl.rcParams.update({'font.family':FONT,'font.size':10,'axes.labelsize':10.5,'axes.titlesize':11,
  'axes.titleweight':'normal','axes.linewidth':.8,'axes.titlepad':10,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
  'xtick.direction':'out','ytick.direction':'out','xtick.major.size':3,'ytick.major.size':3,
  'legend.fontsize':9.3,'legend.frameon':False,'lines.linewidth':1.65,'lines.markersize':5.4,
  'grid.color':'#D7DBDF','grid.alpha':.65,'grid.linewidth':.55,'hatch.linewidth':.4,
  'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path',
  'axes.prop_cycle':mpl.cycler(color=COLORS)})

PANELS={
 '01_libricss':['Overall test set','Overlap-stratified WER'],
 '02_identity':['Short queries under interference'],
 '03_diarization':['Error composition','Speaker-count strata'],
 '04_tse':['Waveform improvement','Unnormalized output power'],
 '05_spatial':['Waveform fidelity','Target transcription'],
 '06_ablation':['Nested channel counts','Spatial controls at 16 channels'],
 '07_realman':['Static source','Moving source'],
 '08_text_context':['Change in attribution error','Damage to correct assignments'],
 '09_error_detection':['Injected-error localization','No-error false positives'],
 '10_audio_language':['Strict output format: development set'],
 '11_fusion':['Transcription error','Recorded runtime trade-off'],
 '12_worst_speaker':['Worst-performing 20% of speakers'],
 '13_temporal':['N = 4 speakers','N = 8 speakers','N = 10 speakers'],
 '14_tse_corrected':['Effect of amplitude normalization','Target-absent threshold sensitivity'],
 '15_tracking':['Tracking under simulated motion'],
 '16_geometry':['Static source','Moving source'],
 '17_format':['Prompt-format sensitivity: development set'],
 '18_wolf':['WOLF: unverified automatic reference'],
 '19_playback':['Source detection','Timing consistency'],
 '20_diarization_slices':['Instantaneous overlap','Reference utterance duration'],
 '21_tse_factors':['Interference and source count','Enrollment duration'],
 'identity_test_robustness':['Closed-set identification','Embedding discrimination'],
 'heldout_identity':['Enrolled-speaker acceptance','Unenrolled false acceptance'],
 'target_extraction_test':['Target transcription','Waveform improvement'],
 'neural_channels_curve':['Transcription error','Waveform fidelity'],
 'neural_phase_controls':['Target transcription','Waveform fidelity'],
 'c1_context_test':['Contextual correction on 129 meetings'],
 'confidence_calibration':['Confidence calibration','Correction effect with 95% CI'],
 'c3_quality_format':['Transcription error','Schema compliance'],
 'c3_format_generalization':['Word recovery','Unmatched output words'],
 'd_test':['Existing pipeline: A/S/L combinations'],
 'common_test':['Shared model: fixed ASR and timestamps'],
 'recovery_damage_cost':['Recovery and damage','Quality and recorded runtime'],
 'tse_corrected_intervals':['Paired target-WER differences'],
 'tse_absence_scores':['SpeakerBeam','Separation + enrollment'],
 'unknown_speaker_detection':['LibriSpeech clean','WOLF: unverified reference'],
 'identity_grid':['Enrollment set size','Imposed overlap','Query duration'],
 'historical_tradeoff':['Recovery, damage, and runtime'],
 'tracking_heatmap':['Raw + embeddings','Separation + embeddings (P)','Direction + embeddings (Q7)','Direction + embeddings (Q16)'],
 'geometry_confusion':['Distance: 0.3 m','Distance: 1 m','Distance: 2 m'],
 'fixed_layout_channels':['Channel energy','Interchannel delay','Repeatability'],
 'saved_recording_channels':['Channel energy','Interchannel delay','Repeatability']}

# Diagram primitives use a 7.2-inch canvas; coordinates are inches.
def canvas(height):
 fig=plt.figure(figsize=(7.2,height));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,7.2),ylim=(0,height));ax.axis('off');fig._designed=True;return fig,ax

def txt(ax,x,y,s,size=10,weight='normal',color=INK,ha='left',va='center',**kw):
 return ax.text(x,y,s,fontsize=size,fontfamily=FONT,fontweight=weight,color=color,ha=ha,va=va,linespacing=1.22,**kw)
def rect(ax,x,y,w,h,fc='white',ec=INK,lw=.8,hatch=None,ls='-',radius=0):
 p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={radius}',facecolor=fc,edgecolor=ec,linewidth=lw,linestyle=ls,hatch=hatch) if radius else Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=lw,linestyle=ls,hatch=hatch)
 ax.add_patch(p);return p

def arr(ax,x1,y1,x2,y2,color=INK,ls='-',rad=0):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.9,color=color,linestyle=ls,connectionstyle=f'arc3,rad={rad}',shrinkA=1,shrinkB=1))

def block(ax,x,y,w,h,title,sub='',color=BLUE):
 rect(ax,x,y,w,h,fc='white',ec=color,lw=1)
 rect(ax,x,y+h-.28,w,.28,fc=to_rgba(color,.12),ec='none')
 txt(ax,x+w/2,y+h-.14,title,10,'bold',ha='center')
 if sub:txt(ax,x+w/2,y+(h-.28)/2,sub,9.2,ha='center')

def grid(ax,x,y,size,selected=(),color=BLUE,labels=False,new=()):
 d=size/4
 rect(ax,x-.045,y-.045,size+.09,size+.09,fc='#F5F7F8',ec='#53616C',lw=.75,radius=.035)
 for i in range(16):
  a=x+(i%4+.5)*d;b=y+(3-i//4+.5)*d
  active=i in selected
  ax.add_patch(Circle((a,b),d*.28,facecolor=color if active else 'white',edgecolor=color if active else '#A6B0B8',lw=.7))
  if i in new:ax.add_patch(Circle((a,b),d*.41,fill=False,edgecolor=ORANGE,lw=1.1))
  if labels:txt(ax,a,b,str(i),6.6,color='white' if active else '#65727C',ha='center')

def number(ax,x,y,n,color=BLUE):
 ax.add_patch(Circle((x,y),.115,facecolor=color,edgecolor='none'));txt(ax,x,y,str(n),9,'bold','white','center')

def footer(ax,w,s):
 ax.plot([.1,7.1],[w,w],color='#BCC5CD',lw=.6);txt(ax,.1,w-.18,s,8.8,color='#52616B')

def novelty():
 fig,ax=canvas(4.5)
 txt(ax,.1,4.31,'From channel quality to speaker-wise transition utility',12,'bold')
 txt(ax,.1,4.02,'(a)  A fixed array, changing conversational demand',10.5,'bold')
 # A causal activity sketch, explicitly schematic and without quantitative values.
 x0=1.25;cols=[1.25,3.15,5.05]
 for x,t,subset in zip(cols,['Window t−1','Window t','Window t+1'],[[0,3,12,15],[0,1,4,5],[2,3,6,7]]):
  txt(ax,x+.55,3.75,t,10,ha='center');grid(ax,x+.18,2.88,.72,subset)
  txt(ax,x+.55,2.67,'Selected subset',8.8,ha='center',color=GRAY)
 for y,spk,col in [(2.33,'Speaker A',BLUE),(2.00,'Speaker B',ORANGE)]:
  txt(ax,.1,y,spk,10);ax.plot([1.16,6.92],[y,y],color='#D7DFE5',lw=.6)
 for x,y,w,c,h in [(1.25,2.23,1.65,BLUE,''),(3.15,2.23,1.65,BLUE,''),(3.15,1.9,1.65,ORANGE,'///'),(5.05,1.9,1.65,ORANGE,'///')]:rect(ax,x,y,w,.19,to_rgba(c,.25),c,.7,h)
 txt(ax,1.98,1.64,'A active',9,ha='center');txt(ax,3.98,1.64,'A + B overlap',9,ha='center');txt(ax,5.88,1.64,'B active',9,ha='center')
 for x in [3.02,4.92]:ax.plot([x,x],[1.83,3.55],ls=':',color=GRAY,lw=.7)
 txt(ax,.1,1.32,'(b)  The proposed prediction target',10.5,'bold')
 block(ax,.12,.50,2.05,.62,'Established components','ASR ranking · sparse attention\nquality/cost · hysteresis',BLUE)
 arr(ax,2.25,.82,2.63,.82)
 block(ax,2.7,.50,4.37,.62,'Speaker × subset × previous state','Predict recovery, damage, and total transition cost',TEAL)
 footer(ax,.32,'Illustrative selections, not measured optima. The array does not move; ADC/USB savings are not claimed.')
 return fig

def architecture():
 fig,ax=canvas(5.35)
 txt(ax,.1,5.14,'Causal subset scheduling with persistent speaker state',12,'bold')
 # Offline teacher explicitly separate from deployable features.
 rect(ax,.12,3.94,6.96,.91,fc='#F7F8F9',ec='#7B858C',ls='--')
 txt(ax,.25,4.66,'OFFLINE TRAINING',9.8,'bold')
 block(ax,.25,4.07,1.65,.42,'Same past state','',GRAY)
 block(ax,2.25,4.07,2.0,.42,'Paired subset replay','',GRAY)
 block(ax,4.63,4.07,2.25,.42,'Recovery / damage / cost','',GRAY)
 arr(ax,1.9,4.28,2.25,4.28);arr(ax,4.25,4.28,4.63,4.28)
 txt(ax,4.45,4.67,'Reference labels are used only here',9,color=GRAY)
 txt(ax,.13,3.67,'ONLINE INFERENCE  ·  observations through t only',10,'bold')
 grid(ax,.23,2.49,.79,[0,3,12,15],labels=True)
 txt(ax,.63,2.25,'Fixed UMA-16',9.8,ha='center');txt(ax,.63,2.03,'16-channel capture',8.8,ha='center',color=GRAY)
 block(ax,1.42,2.38,1.53,.98,'1  Observe','VAD / overlap\nIPD / GCC / budget\nspeaker uncertainty',BLUE)
 block(ax,3.32,2.38,1.65,.98,'2  Predict utility','Per-speaker recovery\nPer-speaker damage\nProbe + switch cost',ORANGE)
 block(ax,5.35,2.38,1.62,.98,'3  Choose subset','Candidate subsets\nKeep or switch\nBudget + abstention',TEAL)
 arr(ax,1.08,2.86,1.42,2.86);arr(ax,2.95,2.86,3.32,2.86);arr(ax,4.97,2.86,5.35,2.86)
 arr(ax,4.15,4.01,4.15,3.4,color=ORANGE,ls='--');txt(ax,4.28,3.72,'learned predictor',8.4,color=GRAY)
 # Current signals bypass policy to processing; arrow tracks through separate lane.
 ax.plot([.62,.62,3.5],[1.86,1.55,1.55],color=BLUE,lw=.9);arr(ax,3.5,1.55,3.5,1.08,BLUE)
 txt(ax,1.85,1.7,'Selected PCM streams',9,color=BLUE,ha='center')
 block(ax,5.35,.68,1.62,1.02,'4  Transfer state','Reuse shared SCM\nWarm up new channels\nPreserve global IDs',TEAL)
 block(ax,2.65,.68,2.32,.65,'5  Separate + recognize','Shared separator / ASR backend',BLUE)
 arr(ax,6.17,2.38,6.17,1.70,TEAL);arr(ax,5.35,1.02,4.97,1.02,TEAL)
 txt(ax,.20,1.16,'Persistent output',9.8,'bold')
 rect(ax,.2,.88,1.97,.17,fc=to_rgba(BLUE,.2),ec=BLUE);txt(ax,.28,.965,'Speaker A:  words + timestamps',8)
 rect(ax,.2,.63,1.97,.17,fc=to_rgba(ORANGE,.2),ec=ORANGE,hatch='///');txt(ax,.28,.715,'Speaker B:  words + timestamps',8)
 arr(ax,2.65,1.0,2.18,1.0,BLUE)
 ax.plot([2.25,2.25,2.05],[.76,1.94,1.94],color=GRAY,ls='--',lw=.8);arr(ax,2.05,1.94,2.05,2.38,GRAY,'--')
 txt(ax,3.62,1.97,'Past confidence / global speaker state',8.8,color=GRAY,ha='center')
 footer(ax,.35,'Proposed architecture. Charge all-channel features, probing, policy, state preparation, separation, and ASR.')
 return fig

def switching():
 fig,ax=canvas(4.85)
 txt(ax,.1,4.66,'What a microphone-subset transition must preserve',12,'bold')
 txt(ax,.1,4.35,'(a)  Channel overlap determines reusable covariance entries',10.5,'bold')
 grid(ax,.25,3.25,.72,[0,1,4,5],labels=True);txt(ax,.61,3.04,'Previous subset',9.5,ha='center')
 grid(ax,1.5,3.25,.72,[1,2,5,6],color=TEAL,labels=True,new=[2,6]);txt(ax,1.86,3.04,'Next subset',9.5,ha='center');arr(ax,1.04,3.61,1.43,3.61)
 txt(ax,2.68,3.94,'Next spatial covariance',10,'bold')
 ids=[1,2,5,6];d=.18;xx=3.03;yy=3.12
 for i,ci in enumerate(ids):
  txt(ax,xx+(i+.5)*d,yy+.84,str(ci),8,ha='center')
  txt(ax,xx-.13,yy+(3-i+.5)*d,str(ci),8,ha='center')
  for j,cj in enumerate(ids):
   reuse=ci in [1,5] and cj in [1,5]
   rect(ax,xx+j*d,yy+(3-i)*d,d,d,to_rgba(BLUE,.32) if reuse else to_rgba(ORANGE,.12),INK,.35,None if reuse else '///')
 rect(ax,4.12,3.64,.19,.19,to_rgba(BLUE,.32),INK,.5);txt(ax,4.42,3.735,'Reuse common-channel block',9.5)
 rect(ax,4.12,3.29,.19,.19,to_rgba(ORANGE,.12),INK,.5,'///');txt(ax,4.42,3.385,'Estimate new rows and columns',9.5)
 txt(ax,4.15,3.02,'Common channels: {1, 5}; new: {2, 6}',9,color=GRAY)
 txt(ax,.1,2.67,'(b)  Account for preparation and overlap during the switch',10.5,'bold')
 # Schematic timeline: no fabricated latency labels or scale.
 ys=[2.22,1.77,1.32];labs=['Old subset','New subset','Global ID']
 for y,lab in zip(ys,labs):txt(ax,.1,y,lab,10);ax.plot([1.18,6.97],[y-.13,y-.13],color='#CED6DB',lw=.55)
 rect(ax,1.24,2.08,2.6,.28,to_rgba(BLUE,.25),BLUE);txt(ax,2.48,2.22,'Continue processing',9,ha='center')
 rect(ax,3.84,2.08,1.05,.28,to_rgba(BLUE,.12),BLUE,hatch='///');txt(ax,4.36,2.22,'Overlap',8.7,ha='center')
 rect(ax,2.62,1.63,1.22,.28,to_rgba(ORANGE,.17),ORANGE,hatch='///');txt(ax,3.23,1.77,'Warm-up / SCM',8.8,ha='center')
 rect(ax,3.84,1.63,1.05,.28,to_rgba(TEAL,.2),TEAL,hatch='///');txt(ax,4.36,1.77,'Crossfade',8.8,ha='center')
 rect(ax,4.89,1.63,2.08,.28,to_rgba(TEAL,.25),TEAL);txt(ax,5.93,1.77,'New-subset processing',9,ha='center')
 rect(ax,1.24,1.18,5.73,.28,'#EEF1F3',GRAY);txt(ax,4.1,1.32,'One continuous speaker identity / time reference',9,ha='center')
 for x in [2.62,3.84,4.89]:ax.plot([x,x],[1.08,2.45],color=GRAY,lw=.6,ls=':')
 arr(ax,1.24,.94,6.97,.94);txt(ax,6.96,.79,'Time (schematic; not to scale)',9,ha='right',color=GRAY)
 txt(ax,.12,.60,'Total cost = features + policy + warm-up + overlapping work + separation + ASR',10,'bold')
 footer(ax,.32,'Proposed state transfer; no measured transition times. Verify waveform continuity and speaker-ID stability.')
 return fig

def gates():
 fig,ax=canvas(4.1)
 txt(ax,.1,3.9,'A falsifiable path from oracle headroom to a deployed policy',12,'bold')
 xs=[.12,2.54,4.96];colors=[BLUE,ORANGE,TEAL]
 content=[('1  Establish headroom','Dynamic oracle\nvs. dev-selected fixed\nand meeting-wise fixed','Same backend and budget\nInclude switching cost'),('2  Learn causal utility','Past-only features\nvs. ranking, cost-aware\nand hysteresis baselines','Paired action replay\nNo free future / full-array ASR'),('3  Validate continuously','Unseen rooms / speakers\nWhole-meeting scoring\nPersistent global speaker IDs','cpWER + speaker damage\nP95/P99 time + total energy')]
 for x,c,(head,body,sub) in zip(xs,colors,content):
  block(ax,x,1.92,2.12,1.55,head,body,c);txt(ax,x+1.06,1.63,sub,9.1,ha='center')
 for x in xs[:-1]:arr(ax,x+2.13,2.68,x+2.39,2.68)
 ax.plot([1.18,1.18,6.04],[1.91,1.08,1.08],color=RED,lw=.85);arr(ax,6.04,1.08,6.04,1.38,RED)
 txt(ax,3.6,1.20,'Gate fails → simplify or stop; do not claim a dynamic-selection benefit',9.4,color=RED,ha='center')
 rect(ax,.12,.49,6.96,.4,fc='#F6F7F8',ec='#A7B0B7',lw=.6)
 txt(ax,3.6,.69,'Illustrative target: ≥2 pp cpWER gain, or ≥25% lower cost within +1 pp cpWER',9.6,ha='center')
 footer(ax,.29,'Proposed criteria, not achieved results. Inspect worst-speaker errors and damage even when average WER improves.')
 return fig

def layout_diagram():
 fig,ax=canvas(3.65)
 txt(ax,.1,3.43,'Fixed recording layout: two front sources and eight rear sources',11.5,'bold')
 rect(ax,.28,.53,4.47,2.61,fc='#FBFCFC',ec='#B7C1C8',lw=.7)
 rect(ax,1.39,2.52,2.15,.42,fc='#F4E7D5',ec='#B8A48B',lw=.7,radius=.05)
 for x in [1.96,2.98]:ax.add_patch(Circle((x,2.73),.10,facecolor=ORANGE,edgecolor=INK,lw=.5))
 txt(ax,2.47,3.08,'Presentation area',10,ha='center')
 grid(ax,2.23,1.92,.46,range(16),color=BLUE)
 txt(ax,2.46,1.79,'UMA-16',9.2,ha='center')
 pts=[(1.55,1.57),(2.02,1.3),(2.89,1.28),(3.48,1.6),(4.04,2.03),(.69,.85),(1.47,.68),(4.29,.93)]
 for x,y in pts:ax.add_patch(Circle((x,y),.105,facecolor=BLUE,edgecolor=INK,lw=.5))
 for a in [(2.46,2.15,3.9,1.9,8,173),(2.46,1.95,4.9,2.7,10,170)]:
  x,y,w,h,t1,t2=a;ax.add_patch(Arc((x,y-h/2),w,h,theta1=t1,theta2=t2,edgecolor='#B9C4CB',lw=.6,ls='--'))
 txt(ax,4.98,2.68,'Known',10.5,'bold');txt(ax,4.98,2.25,'• Layout unchanged\n• 2 front + 8 rear sources\n• One fixed array',9.5)
 txt(ax,4.98,1.72,'Not measured',10.5,'bold');txt(ax,4.98,1.25,'• Source angles / distances\n• Height differences\n• USB-to-source mapping',9.5)
 footer(ax,.31,'Redrawn from the user-provided schematic. Positions are illustrative; no angular or distance ground truth is implied.')
 return fig

def core_effects():
 p=json.loads((ROOT/'results/extension_20261116/report/paired_contrasts.json').read_text())
 specs=[('D','A','A+S','cpwer','Pipeline: A → A+S'),('D','S','A+S','cpwer','Pipeline: S → A+S'),('D','A+S','A+S+L','cpwer','Pipeline: A+S → A+S+L'),('common','A_unknown','A+S_unknown','cpwer','Shared model: A → A+S'),('common','A+S_unknown','A+S+L_unknown','cpwer','Shared: A+S → A+S+L'),('confidence','before','gated','wder','Baseline → confidence gate')]
 fig=plt.figure(figsize=(7.2,4.38));axes=[fig.add_axes([.31,.46,.39,.42]),fig.add_axes([.31,.175,.39,.10])];fig._designed=True
 fig.text(.015,.96,'(a)  Transcription error: paired cpWER differences',fontsize=11,fontweight='bold',fontfamily=FONT)
 fig.text(.735,.90,'Δ (pp) [95% CI]',fontsize=9.5,fontweight='bold',fontfamily=FONT)
 fig.text(.015,.33,'(b)  Speaker attribution: paired WDER difference',fontsize=11,fontweight='bold',fontfamily=FONT)
 for j,(study,left,right,metric,label) in enumerate(specs):
  r=next(r for r in p if (r['study'],r['left'],r['right'],r['metric'])==(study,left,right,metric));ax=axes[j==5];y=j if j<5 else 0;v,lo,hi=[100*r[k] for k in ['mean','low','high']];c=TEAL if hi<0 else RED if lo>0 else GRAY
  ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=5.6,capsize=3.5,color=c,lw=1.25)
  ax.text(-.055,y,label,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=9.6)
  ax.text(1.09,y,f'{v:+.2f} [{lo:+.2f}, {hi:+.2f}]',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=9.4,color=c)
 for ax in axes:
  ax.axvline(0,color=INK,lw=.8,ls='--');ax.set_yticks([]);ax.grid(axis='x',color='#D8DEE3',lw=.5);ax.spines[['left','top','right']].set_visible(False);ax.tick_params(labelsize=9.4);ax.set_xlabel('Change (pp); negative is better',fontsize=9.8)
 axes[0].set(xlim=(-12.5,4.0),ylim=(4.65,-.65),xticks=[-12,-8,-4,0,4]);axes[0].axhline(2.5,color='#C8CFD4',lw=.7)
 axes[1].set(xlim=(-.14,.12),ylim=(.6,-.6),xticks=[-.1,0,.1])
 fig.text(.015,.025,'129 meeting clusters. Separate metrics and model architectures; do not pool the effects.',fontfamily=FONT,fontsize=9,color=GRAY)
 return fig

CUSTOM={'novelty_problem':novelty,'proposed_scheduler':architecture,'switching_cost':switching,'research_gates':gates,'fixed_layout_diagram':layout_diagram,'core_effects':core_effects}

def translate(fig):
 # Update axis formatters rather than ephemeral tick Text instances.
 for ax in fig.axes:
  ax.set_xlabel(en(ax.get_xlabel()));ax.set_ylabel(en(ax.get_ylabel()));ax.set_title(en(ax.get_title()))
  for axis in [ax.xaxis,ax.yaxis]:
   labels=axis.get_ticklabels()
   if any(re.search('[가-힣]',t.get_text()) for t in labels):
    locs=axis.get_ticklocs();axis.set_major_locator(FixedLocator(locs));axis.set_ticklabels([en(t.get_text()) for t in labels])
  for l in ax.lines:l.set_label(en(l.get_label()))
  for c in ax.containers:c.set_label(en(c.get_label()))
 for t in fig.findobj(Text):
  t.set_text(en(t.get_text()));t.set_fontfamily(FONT)
  if t.get_fontsize()<9:t.set_fontsize(9)

def rebuild_special(fig,name):
 """Change statistical layouts where categories or long labels need a new form."""
 old=[a for a in fig.axes if not hasattr(a,'_colorbar')]
 if name=='06_ablation':
  series=[(l.get_label(),np.array(l.get_ydata(),float)) for l in old[0].lines]
  plt.close(fig);fig,axs=plt.subplots(1,2,figsize=(7.2,3.25),gridspec_kw={'width_ratios':[1,1.4]})
  for j,(label,v) in enumerate(series):
   axs[0].plot([2,4,8,16],v[:4][::-1],'-o',label=en(label),color=[BLUE,TEAL][j]);axs[1].plot(v[4:],np.arange(4)+(j-.5)*.16,'o',label=en(label),color=[BLUE,TEAL][j])
  axs[0].set(xscale='log',xticks=[2,4,8,16],xticklabels=['2','4','8','16'],xlabel='Input channels',ylabel='SI-SDRi (dB)')
  axs[1].set(yticks=range(4),yticklabels=['Duplicated mono','Magnitude only','Random phase','Mismatched response'],xlabel='SI-SDRi (dB)',ylim=(3.5,-.5));fig._special=True
 elif name in ['05_spatial','neural_phase_controls','07_realman','10_audio_language','18_wolf']:
  arrays=[]
  for ax in old:
   patches=[p for p in ax.patches if isinstance(p,Rectangle)]
   horizontal=name=='neural_phase_controls';v=[p.get_width() if horizontal else p.get_height() for p in patches]
   labs=[t.get_text() for t in (ax.get_yticklabels() if horizontal else ax.get_xticklabels())]
   arrays.append((labs,v,ax.get_xlabel() if horizontal else ax.get_ylabel()))
  plt.close(fig);fig,axs=plt.subplots(1,len(arrays),figsize=(7.2,3.7),squeeze=False)
  for k,(ax,(labels,vals,xlabel)) in enumerate(zip(axs.flat,arrays)):
   for j,v in enumerate(vals):ax.barh(j,v,height=.59,color=to_rgba(COLORS[j%8],.22),edgecolor=COLORS[j%8],linewidth=.9,hatch=HATCHES[j%8])
   ax.set(yticks=range(len(labels)),yticklabels=[en(l) for l in labels],xlabel=en(xlabel));ax.invert_yaxis();ax.margins(x=.25)
   for j,v in enumerate(vals):ax.annotate(f'{v:.2f}',(v,j),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=9)
   if k:ax.set_yticklabels([])
  fig._special=True
 elif name=='08_text_context':
  data=[[(l.get_label(),np.asarray(l.get_ydata(),float)) for l in ax.lines if len(l.get_ydata())==7] for ax in old]
  plt.close(fig);fig,axs=plt.subplots(1,2,figsize=(7.2,3.55),sharey=True)
  for ax,ss,xlabel in zip(axs,data,['WDER change (pp)','Assignment damage (%)']):
   for j,(lab,v) in enumerate(ss):ax.plot(v,np.arange(7)+(j-.5)*.15,['o','s'][j],label=en(lab),color=COLORS[j],markersize=5)
   ax.set(xlabel=xlabel,yticks=range(7),yticklabels=['None','Current','2 neighbors','5 neighbors','Shuffled','Unrelated','Oracle']);ax.axvline(0,color=GRAY,lw=.7);ax.set_ylim(6.6,-.6)
  fig._special=True
 return fig

def heatmap_layout(fig,name):
 if name=='tracking_heatmap':
  axs=fig.axes[:4];cb=fig.axes[4];fig.set_size_inches(7.2,5.25)
  pos=[(.10,.58,.34,.32),(.56,.58,.34,.32),(.10,.13,.34,.32),(.56,.13,.34,.32)]
  for i,(ax,p) in enumerate(zip(axs,pos)):
   ax.set_position(p);ax.set_title(f'({chr(97+i)}) {PANELS[name][i]}',loc='left',fontsize=10.5,pad=7);ax.set_title('');ax.set_ylabel('Voice-similarity quintile' if i%2==0 else '');ax.set_xlabel('Source separation angle (°)',fontsize=10);ax.tick_params(labelsize=9)
   if i%2:ax.tick_params(labelleft=False)
   for t in ax.texts:
    t.set_fontsize(9.4)
    x,y=t.get_position();rgba=ax.images[0].cmap(ax.images[0].norm(ax.images[0].get_array()[int(y),int(x)]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2];t.set_color('white' if lum<.57 else INK)
  cb.set_position([.94,.17,.014,.69]);cb.set_ylabel('DER (%)',fontsize=10);fig._designed=True
 elif name=='geometry_confusion':
  fig.set_size_inches(7.2,2.7)
  for i,ax in enumerate(fig.axes[:3]):
   ax.set_position([.08+i*.285,.23,.245,.64]);ax.set_title('');ax.set_title(f'({chr(97+i)}) {PANELS[name][i]}',loc='left',fontsize=10.5,pad=8);ax.set_ylabel('Reference azimuth (°)' if i==0 else '');ax.set_xlabel('Estimated azimuth (°)',fontsize=9.8)
   if i:ax.tick_params(labelleft=False)
  fig.axes[3].set_position([.94,.23,.012,.64]);fig.axes[3].set_ylabel('Probability',fontsize=10);fig._designed=True
 elif name in ['fixed_layout_channels','saved_recording_channels']:
  axs=[ax for ax in fig.axes if not hasattr(ax,'_colorbar')];cbs=[ax for ax in fig.axes if hasattr(ax,'_colorbar')];fig.set_size_inches(7.2,3.6)
  for cb in cbs:cb._colorbar.remove()
  for i,ax in enumerate(axs):
   ax.set_position([.09+i*.303,.38,.255,.49]);ax.set_title('');ax.set_title(f'({chr(97+i)}) {PANELS[name][i]}',loc='left',fontsize=10.5,pad=10);ax.set_ylabel('USB index (? = not detected)' if i==0 else '');ax.set_xlabel('PCM channel',fontsize=10)
   if i:ax.tick_params(labelleft=False)
   mat=ax.images[0].get_array()
   cax=fig.add_axes([.09+i*.303,.115,.255,.03]);fig.colorbar(ax.images[0],cax=cax,orientation='horizontal');cax.set_xlabel(['RMS (dBFS)','GCC delay (samples)','IPD cosine'][i],fontsize=9.5);cax.tick_params(labelsize=9,length=2);cax.xaxis.set_major_locator(MaxNLocator(3))
  fig._designed=True
 return fig

def redesign(fig,name,concept=False):
 paper_style()
 if name in CUSTOM:
  plt.close(fig);return CUSTOM[name]()
 translate(fig);fig=rebuild_special(fig,name);translate(fig)
 if name in ['tracking_heatmap','geometry_confusion','fixed_layout_channels','saved_recording_channels']:return heatmap_layout(fig,name)
 axs=[a for a in fig.axes if not hasattr(a,'_colorbar')]
 n=len(axs);h=3.35 if n<=2 else 3.15
 if name in ['d_test','common_test','c1_context_test','tse_corrected_intervals','c3_quality_format']:h=4.05
 if name in ['05_spatial','neural_phase_controls','07_realman','10_audio_language','18_wolf','08_text_context']:h=3.65
 fig.set_size_inches(7.2,h)
 handles={}
 for i,ax in enumerate(axs):
  hh,ll=ax.get_legend_handles_labels()
  for a,l in zip(hh,ll):
   if l and not l.startswith('_'):handles[en(l)]=a
  if ax.legend_ is not None:ax.legend_.remove()
  ax.set_title('');ax.set_title(f'({chr(97+i)}) {PANELS.get(name,[name]*n)[i]}' if n>1 else PANELS.get(name,[name])[0],loc='left',fontsize=11,pad=11,fontfamily=FONT)
  ax.spines[['top','right']].set_visible(False)
  for sp in ax.spines.values():sp.set_linewidth(.8);sp.set_color(INK)
  ax.tick_params(labelsize=9.5,width=.75,length=3,pad=3)
  ax.xaxis.label.set_fontsize(10.5);ax.yaxis.label.set_fontsize(10.5)
  ax.grid(False)
  horizontal=name in ['d_test','common_test','c1_context_test','tse_corrected_intervals','c3_quality_format','05_spatial','neural_phase_controls','07_realman','10_audio_language','18_wolf','08_text_context'] or (name in ['confidence_calibration','06_ablation'] and i==1)
  ax.grid(axis='x' if horizontal else 'y',color='#D2D8DD',alpha=.7,lw=.55)
  if horizontal:ax.xaxis.set_major_locator(MaxNLocator(5))
  else:ax.yaxis.set_major_locator(MaxNLocator(5))
  # Short category labels are upright and centered at publication size.
  for t in ax.get_xticklabels():
   t.set_rotation(0);t.set_ha('center');t.set_fontfamily(FONT)
  for t in ax.get_yticklabels():t.set_fontfamily(FONT)
  for j,l in enumerate(ax.lines):
   if len(l.get_xdata())>=2 and l.get_marker() not in [None,'None','','_','|']:
    l.set_markersize(5.5);l.set_markeredgecolor('white');l.set_markeredgewidth(.55);l.set_marker(['o','s','^','D','v'][j%5])
   l.set_linewidth(1.5 if len(l.get_xdata())>2 else 1.1)
  for j,container in enumerate(ax.containers):
   if not hasattr(container,'patches'):continue
   for k,p in enumerate(container.patches):
    col=p.get_edgecolor() if getattr(fig,'_special',False) else p.get_facecolor();col=(*col[:3],1);p.set_alpha(None);p.set_facecolor(to_rgba(col,.22));p.set_edgecolor(col);p.set_linewidth(.95);p.set_hatch(HATCHES[(j if len(ax.containers)>1 else k)%8])
  for t in ax.texts:t.set_fontsize(9.3);t.set_fontfamily(FONT)
 # Make category strings fit without shrinking the type.
 for ax in axs:
  texts=[t.get_text() for t in ax.get_xticklabels()]
  if any(len(t)>12 and '\n' not in t for t in texts):
   ax.set_xticks(ax.get_xticks(),[textwrap.fill(t,13,break_long_words=False) for t in texts])
 # D charts: one aligned estimate column, with visual emphasis on the tested contrast.
 if name in ['d_test','common_test']:
  ax=axs[0]
  for t in list(ax.texts):t.remove()
  patches=ax.patches
  for j,p in enumerate(patches):
   lab=ax.get_yticklabels()[j].get_text();col=CONDITION_COLORS[lab]
   p.set(facecolor=to_rgba(col,.19),edgecolor=col,hatch='///' if lab=='A+S' else '\\\\' if lab=='A+S+L' else '')
   ax.text(1.015,j,f'{p.get_width():.2f}',transform=ax.get_yaxis_transform(),va='center',fontsize=10)
  ax.text(1.015,1.035,'Mean',transform=ax.transAxes,fontsize=9.5,fontweight='bold')
  ax.set_xlim(0,75);ax.set_xlabel('cpWER (%) · mean and 95% CI')
 if name=='neural_channels_curve':
  for ax in axs:ax.set_xscale('log',base=2);ax.set_xticks([2,4,8,16],['2','4','8','16']);ax.set_xlim(1.7,19);ax.xaxis.set_minor_locator(NullLocator())
  for t in list(axs[0].texts):t.remove()
 if name=='06_ablation':axs[0].xaxis.set_minor_locator(NullLocator())
 if name in ['02_identity','identity_test_robustness','heldout_identity','unknown_speaker_detection']:
  for ax in axs:ax.set_xscale('log',base=2);ax.set_xticks([.5,1,2,4,8],['0.5','1','2','4','8']);ax.xaxis.set_minor_locator(NullLocator());ax.set_xlim(.43,9.3)
 if name=='identity_grid':
  axs[0].set_xticks([2,4,6,8,10]);axs[1].set_xticks([0,.2,.4,.6,.8]);axs[2].set_xscale('log',base=2);axs[2].set_xticks([.5,1,2,4,8],['0.5','1','2','4','8']);axs[2].xaxis.set_minor_locator(NullLocator())
 if name=='07_realman':
  for ax in axs:ax.set_xlim(0,36)
 if name=='16_geometry':
  for ax in axs:ax.set_ylim(2.3,3.2);ax.set_yticks([2.4,2.6,2.8,3.0,3.2])
 if name=='historical_tradeoff':
  offsets={'S':(-15,-14),'A+S':(7,9),'None':(6,8),'A':(6,8),'L':(6,8),'A+L':(6,8),'S+L':(-28,8),'A+S+L':(6,8)}
  for t in axs[0].texts:
   if t.get_text() in offsets:t.set_position(offsets[t.get_text()])
 if name=='recovery_damage_cost':
  shifts=[{'None':(-4,11),'A':(-24,11),'A+L':(9,-13),'L':(8,5),'A+S':(-21,12),'S':(-24,-12),'S+L':(9,-14),'A+S+L':(9,8)}, {'None':(4,10),'A':(-26,7),'S':(-21,10),'L':(6,7),'A+S':(-30,-12),'A+L':(4,11),'S+L':(6,8),'A+S+L':(7,-11)}]
  for ax,offsets in zip(axs,shifts):
   for t in ax.texts:
    if t.get_text() in offsets:t.set_position(offsets[t.get_text()]);t.set_bbox(dict(facecolor='white',edgecolor='none',pad=.3,alpha=.85))
 if name in ['11_fusion','12_worst_speaker','historical_tradeoff','recovery_damage_cost']:
  for ax in axs:
   if len(ax.patches)==8:
    for p,label in zip(ax.patches,CONDITIONS):
     col=CONDITION_COLORS[label];p.set(facecolor=to_rgba(col,.22),edgecolor=col)
   if len(ax.collections)==8:
    for sc,label in zip(ax.collections,CONDITIONS):sc.set_facecolor(CONDITION_COLORS[label]);sc.set_edgecolor('white');sc.set_linewidth(.6)
   for t in list(ax.texts):
    if t.get_text() in CONDITIONS and hasattr(t,'xy'):
     ax.annotate(t.get_text(),t.xy,xytext=t.get_position(),textcoords='offset points',fontsize=9.3,fontfamily=FONT,arrowprops=dict(arrowstyle='-',color='#7C858C',lw=.55,shrinkA=2,shrinkB=4),bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.9));t.remove()
 if name=='19_playback':
  # Log axis preserves small timing residuals and large failed-probe outliers.
  axs[1].set_yscale('log');axs[1].set_ylabel('Timing residual (ms; log scale)')
 if name=='historical_tradeoff':
  # Preserve the original area encoding and supply the previously missing key.
  for rate in [.1,.3,.5]:handles[f'Damage {rate*100:.0f}%']=Line2D([],[],ls='',marker='o',markersize=np.sqrt(35+400*rate),mec=GRAY,mfc='white')
 if name=='confidence_calibration':
  # Numerics belong above their corresponding estimates, not on the error bars.
  for j,t in enumerate(axs[1].texts):t.set_fontsize(8.8)
 if name in ['c3_quality_format']:
  axs[1].set_yticklabels([]);axs[1].set_xlim(0,115)
 if name=='tse_absence_scores':
  # Full-range CDF remains visible. The inset resolves the dense main-score range.
  ax=axs[1];inset=ax.inset_axes([.10,.48,.48,.38]);
  for l in ax.lines:
   if len(l.get_xdata())>3:inset.step(l.get_xdata(),l.get_ydata(),where='post',color=l.get_color(),lw=1)
  inset.set(xlim=(-40,5),ylim=(0,1));inset.set_xticks([-40,-20,0]);inset.set_yticks([0,.5,1]);inset.tick_params(labelsize=7.8,length=2);inset.set_title('Main score range',fontsize=8.5,pad=3);inset.grid(axis='y',alpha=.2)
 # A shared, aligned legend reserves actual space below the panels.
 legend_rows=0
 if handles:
  labels=list(handles);maxlen=max(map(len,labels));ncol=2 if maxlen>25 else min(4,len(labels));ncol=1 if maxlen>45 else ncol
  if name=='03_diarization':ncol=3
  legend_rows=int(np.ceil(len(labels)/ncol))
  fig.legend(list(handles.values()),labels,ncol=ncol,loc='lower center',bbox_to_anchor=(.50,.008),columnspacing=1.35,handlelength=2,handletextpad=.5,fontsize=9.2)
 bottom=.11+.055*legend_rows
 try:fig.tight_layout(rect=[0,bottom, .96 if name in ['d_test','common_test'] else 1,.98],pad=.75,w_pad=1.3,h_pad=1)
 except ValueError:fig.tight_layout(pad=1)
 # Side-by-side plots should never duplicate long category labels.
 if name in ['05_spatial','neural_phase_controls','07_realman']:fig.subplots_adjust(wspace=.25)
 fig._designed=True
 return fig
