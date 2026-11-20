"""Redraw saved research evidence. No inference, audio I/O, or source mutation.

Run: .venv/bin/python scripts/publication_figures.py
Historical aggregation expressions are reused from research_charts.py; all artists
and vector/raster exports are newly constructed. Main results use new layouts.
"""
from pathlib import Path
import sys, json, csv, hashlib, textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.colors import to_rgba
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from aslbench.research_charts import readcsv,mean
from publication_design import redesign, UNTRANSLATED, FONT
OUT=ROOT/'results/publication_20261118';FIG=OUT/'figures';FIG.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'results/completion_20261116';PRIOR=ROOT/'results/recovery_20261116'
EXT=ROOT/'results/extension_20261116';OFF=ROOT/'results/offline_completion_20261116/statistics'
C=['#285F82','#D88836','#2D8A78','#8A6DAA','#B34C4C','#627F92','#555D68','#B79A59']
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.5,'axes.labelsize':10.5,
 'axes.titlesize':11,'axes.titleweight':'medium','axes.titlepad':13,'axes.unicode_minus':False,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.65,
 'ytick.major.width':.65,'xtick.labelsize':9,'ytick.labelsize':9,'grid.color':'#DCE3E8',
 'grid.linewidth':.6,'grid.alpha':.7,'axes.axisbelow':True,'lines.linewidth':1.7,'lines.markersize':5,
 'legend.fontsize':8.5,'legend.frameon':False,'axes.prop_cycle':matplotlib.cycler(color=C),
 'figure.dpi':120,'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path'})
ENTRIES={};DATA={}
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else float(a))+'\n')
def numeric(v):
 try:return np.asarray(v,dtype=float).tolist()
 except (TypeError,ValueError):return [str(x) for x in v]
def artist_data(fig):
 rows=[]
 for ax in fig.axes:
  a={'xlabel':ax.get_xlabel(),'ylabel':ax.get_ylabel(),'title':ax.get_title(),
     'xtick_labels':[t.get_text() for t in ax.get_xticklabels()], 'ytick_labels':[t.get_text() for t in ax.get_yticklabels()],
     'lines':[{'label':l.get_label(),'x':numeric(l.get_xdata()),'y':numeric(l.get_ydata())} for l in ax.lines],
     'rectangles':[{'x':p.get_x(),'y':p.get_y(),'width':p.get_width(),'height':p.get_height()} for p in ax.patches if isinstance(p,Rectangle)],
     'images':[numeric(im.get_array()) for im in ax.images],
     'collections':[{'offsets':numeric(c.get_offsets()),'segments':[numeric(s) for s in c.get_segments()] if hasattr(c,'get_segments') else []} for c in ax.collections]}
  rows.append(a)
 return rows
def polish(fig,concept=False):
 if concept:return
 for i,ax in enumerate(fig.axes):
  if ax.get_label()=='<colorbar>' or hasattr(ax,'_colorbar'):continue
  if len(fig.axes)>1:
   title=ax.get_title();ax.set_title('');ax.set_title(f'({chr(97+i)}) '+title,loc='left')
  ax.tick_params(length=3)
  for j,l in enumerate(ax.lines):
   if len(l.get_xdata())>2 and l.get_marker()=='o':
    l.set_marker(['o','s','^','D','v'][j%5]);l.set_markeredgecolor('white');l.set_markeredgewidth(.6)
  for p in ax.patches:
   if isinstance(p,Rectangle):p.set_edgecolor('#34424C');p.set_linewidth(.55);p.set_alpha(.91)
  ax.margins(x=.09)
 if not getattr(fig,'_manual_layout',False):fig.tight_layout(pad=1.2,w_pad=2.1,h_pad=2)
def save(fig,name,title='',caption='',source='',concept=False):
 original_axes=artist_data(fig)
 fig=redesign(fig,name,concept)
 DATA[name]=artist_data(fig)
 for ext in ['svg','pdf','png']:fig.savefig(FIG/(name+'.'+ext),bbox_inches='tight',pad_inches=.12,dpi=300)
 from matplotlib.text import Text
 labels=[t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
 dump(FIG/(name+'.data.json'),{'id':name,'status':'proposed_concept' if concept else 'saved_experiment_results','axes':DATA[name], 'source_axes':original_axes, 'rendered_text':labels,'font':FONT,'figure_inches':fig.get_size_inches().tolist()})
 plt.close(fig);ENTRIES[name]={'id':name,'title':title,'caption':caption,'source':source,'concept':concept}
 print('DRAWN',name,flush=True)
def bar(ax,labels,values,ylabel,colors=None):
 vals=np.array(values,float);x=np.arange(len(vals))
 ax.bar(x,vals,width=.62,color=colors or C[:len(vals)])
 ax.set(xticks=x,xticklabels=labels,ylabel=ylabel);ax.grid(axis='y');ax.margins(y=.22)
 for i,v in enumerate(vals):
  if np.isfinite(v):ax.annotate(f'{v:.2f}',(i,v),xytext=(0,5 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
def hbars(ax,labels,values,xlabel,colors=None,lo=None,hi=None):
 y=np.arange(len(values));colors=colors or [C[0]]*len(y)
 ax.barh(y,values,height=.57,color=colors,edgecolor='#34424C',linewidth=.55)
 if lo is not None:ax.errorbar(values,y,xerr=np.array([np.array(values)-lo,np.array(hi)-values]),fmt='none',ecolor='#283D4B',capsize=3,lw=.9)
 ax.set(yticks=y,yticklabels=labels,xlabel=xlabel);ax.invert_yaxis();ax.grid(axis='x');ax.margins(x=.18)
 for j,v in enumerate(values):ax.annotate(f'{v:.2f}',(hi[j] if hi is not None else v,j),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)

def historical():
 """Execute only pure plotting blocks; replace the old writer and style in full."""
 names=['result_highlights','libricss_official_summary','clean_identity','diarization','community1','sortformer','target_extraction','spatial','realman_localization','text_correction','controlled_error_detection','real_error_detection','audio_language','fusion','fusion_worst_speaker','fusion_pairwise_recovery','temporal_factorial','notsofar_official_asr','wolf_identity','clean_counterfactual']
 data={n:readcsv(PRIOR/'report'/(n+'.csv')) for n in names}
 src=(ROOT/'aslbench/research_charts.py').read_text()
 block=src[src.index("    rows=data['result_highlights']"):src.index('    # Preserve existing requested figure families')]
 # Correct the historical plot's label lookup: the CSV stores OV10, not 10.
 # Scores and source tables are unchanged; all six overlap strata are now visible.
 block=block.replace("str(r['condition']).removesuffix('.0')==condition", "str(r['condition']).removeprefix('OV').removesuffix('.0')==condition")
 scope=dict(globals(),root=OLD,prior=PRIOR,data=data,palette=C)
 exec(compile(textwrap.dedent(block),'historical_plot_calculations','exec'),scope)
 return data

def main_results():
 s=read(EXT/'report/summaries.json');pc=read(EXT/'report/paired_contrasts.json')
 titles={r['id']:r for r in read(EXT/'report/figures.json')}
 def finish(fig,name):
  t=titles[name];save(fig,name,t['title'],t['caption'],'extension_20261116/report/summaries.json')
 durations=[.5,1,2,4,8];identity=readcsv(EXT/'report/A1_test_conditions.csv')
 fig,axes=plt.subplots(1,2,figsize=(10,3.7))
 for k in [1,2,3]:
  rr=[r for r in identity if r['N']==10 and r['K']==k and (k==1 or (r['SIR']==0 and r['imposed_overlap']==.6))]
  for ax,key,scale in [(axes[0],'top1_accuracy',100),(axes[1],'mean_margin',1)]:
   ax.plot(durations,[scale*np.average([r[key] for r in rr if r['duration']==d],weights=[r['n_trials'] for r in rr if r['duration']==d]) for d in durations],'-o',label=f'K = {k}')
   ax.set(xticks=durations,xlabel='질의 음성 길이 (s)');ax.grid()
 axes[0].set(ylabel='등록 후보 중 1위 정확도 (%)',ylim=(0,104));axes[1].set_ylabel('목표 − 비목표 유사도');axes[0].legend(ncol=3,loc='lower right');finish(fig,'identity_test_robustness')
 fig,axes=plt.subplots(1,2,figsize=(10,3.7))
 for rule,style,label in [('development_eer_threshold','-o','개발 EER 기준'),('development_far05_threshold','--s','개발 FAR 5% 기준')]:
  rr=sorted([r for r in s['identity_detection'] if r['N']==10 and r['rule']==rule],key=lambda r:r['duration'])
  for ax,key in zip(axes,['true_positive_rate','false_positive_rate']):ax.plot([r['duration'] for r in rr],[100*r[key] for r in rr],style,label=label);ax.set(xlabel='질의 음성 길이 (s)',ylim=(-3,104),xticks=durations);ax.grid()
 axes[0].set_ylabel('등록 화자 수락률 (%)');axes[1].set_ylabel('미등록 화자 오수락률 (%)');axes[0].legend(loc='lower right');finish(fig,'heldout_identity')
 fig,axes=plt.subplots(1,2,figsize=(10,3.7));tse=readcsv(EXT/'report/A3_test.csv')
 for m,label in [('speakerbeam','SpeakerBeam'),('blind_css_enrollment_selection','분리 후 등록 음색 선택')]:
  for ax,key,scale in [(axes[0],'wer',100),(axes[1],'si_sdri',1)]:
   ax.plot([2,3],[scale*mean([r for r in tse if r['target_present'] and r['condition']==m and r['K']==k],key) for k in [2,3]],'-o',label=label)
   ax.set(xlabel='혼합 원음 수 K',xticks=[2,3]);ax.grid()
 axes[0].set(ylabel='대상 WER (%) ↓',ylim=(0,None));axes[1].set_ylabel('SI-SDR 개선량 (dB) ↑');axes[0].legend();finish(fig,'target_extraction_test')
 by={r['condition']:r for r in s['neural']};fig,axes=plt.subplots(1,2,figsize=(10,3.9))
 for kind,label in [('mask','평균 마스크'),('mvdr','평균 마스크 + MVDR')]:
  rr=[by[f'{kind}_{m}ch'] for m in [2,4,8,16]]
  for ax,key,scale in [(axes[0],'wer',100),(axes[1],'si_sdri',1)]:ax.plot([2,4,8,16],[scale*r[key] for r in rr],'-o',label=label);ax.set(xticks=[2,4,8,16],xlabel='입력 채널 수');ax.grid()
 axes[0].set(ylabel='대상 WER (%) ↓',ylim=(55,85));axes[1].set_ylabel('SI-SDR 개선량 (dB) ↑');axes[1].axhline(0,color='#738391',ls=':',lw=.8)
 axes[0].legend(loc='lower left');axes[0].text(.98,.98,'같은 4개 중첩 부분집합\n채널 수와 기하 배치가 함께 변함',transform=axes[0].transAxes,ha='right',va='top',fontsize=8,color='#667582')
 finish(fig,'neural_channels_curve')
 names=['mvdr_16ch','mvdr_duplicate_mono16','mvdr_phase_perturbed16','mvdr_reference_phase16'];labels=['원래 16채널','단일 채널 복제','위상 무작위화','기준 채널 위상']
 fig,axes=plt.subplots(1,2,figsize=(10,3.7))
 for ax,key,scale in [(axes[0],'wer',100),(axes[1],'si_sdri',1)]:hbars(ax,labels,[by[n][key]*scale for n in names],'WER (%) ↓' if key=='wer' else 'SI-SDR 개선량 (dB) ↑',C[:4])
 finish(fig,'neural_phase_controls')
 contexts=['none','current','neighbors2','neighbors5','shuffled','unrelated','oracle'];labs=['문맥 없음','현재 발화','주변 2발화','주변 5발화','순서 교란','무관 문맥','정답 문맥']
 fig,ax=plt.subplots(figsize=(9.4,4.1))
 for conf,offset,col,marker,label in [(False,-.13,C[0],'o','신뢰도 미제공'),(True,.13,C[1],'s','신뢰도 제공')]:
  rr=[next(r for r in s['C1'] if r['context']==c and r['confidence']==conf) for c in contexts];v=np.array([100*r['delta'] for r in rr]);lo=np.array([100*r['delta_low'] for r in rr]);hi=np.array([100*r['delta_high'] for r in rr])
  ax.errorbar(v,np.arange(7)+offset,xerr=[v-lo,hi-v],fmt=marker,color=col,capsize=3,label=label)
 ax.axvline(0,color='#687985',lw=.8,ls='--');ax.set(yticks=range(7),yticklabels=labs,xlabel='교정 후 − 교정 전 WDER (pp); 음수 = 개선');ax.invert_yaxis();ax.grid(axis='x');ax.legend(loc='lower right');finish(fig,'c1_context_test')
 bins=read(EXT/'speaker_confidence/reliability.json')['bins'];fig,axes=plt.subplots(1,2,figsize=(10,3.8))
 axes[0].plot([0,1],[0,1],ls='--',color='#84919B',lw=1,label='완전 보정');axes[0].plot([r['confidence'] for r in bins],[r['accuracy'] for r in bins],'-o',label='평가 자료');axes[0].set(xlabel='예측 화자 정답 확률',ylabel='관측 화자 정답 비율',xlim=(0,1),ylim=(0,1));axes[0].legend();axes[0].grid()
 rr=[next(r for r in pc if r['study']=='confidence' and r['left']=='before' and r['right']==c and r['metric']=='wder') for c in ['unconditional','gated']]
 v=np.array([100*r['mean'] for r in rr]);axes[1].errorbar(v,[0,1],xerr=[v-[100*r['low'] for r in rr],[100*r['high'] for r in rr]-v],fmt='o',capsize=4,color=C[0]);axes[1].set(yticks=[0,1],yticklabels=['모든 교정 적용','신뢰도 기준 적용'],xlabel='교정 전 대비 WDER 변화 (pp)',ylim=(1.7,-.7));axes[1].axvline(0,color='#687985',ls='--');axes[1].grid(axis='x')
 for j,r in enumerate(rr):axes[1].annotate(f"{100*r['mean']:+.3f} [{100*r['low']:+.3f}, {100*r['high']:+.3f}]",(100*r['mean'],j),xytext=(0,16),textcoords='offset points',ha='center',fontsize=8)
 finish(fig,'confidence_calibration')
 labels=['T0 · 전사→텍스트','T1 · 원음','T2 · 원음+ASR','T3 · 공간 처리','T4 · 분리 출력','잘못된 힌트','정답 전사 입력'];fig,axes=plt.subplots(1,2,figsize=(11,4.3));rr=s['C3']
 hbars(axes[0],labels,[100*r['cpwer'] for r in rr],'cpWER (%) ↓',C[:7],np.array([100*r['low'] for r in rr]),np.array([100*r['high'] for r in rr]))
 hbars(axes[1],labels,[100*r['valid_schema'] for r in rr],'요구한 화자별 형식 준수율 (%) ↑',C[:7]);finish(fig,'c3_quality_format')
 fig,axes=plt.subplots(1,2,figsize=(10,3.6));rr=s['C3_format'];labs=['화자별 JSON','일반 전사','단일 text JSON']
 for ax,key,label in [(axes[0],'lexical_recall','단어 다중집합 Recall (%) ↑'),(axes[1],'extra_per_reference','미대응 출력 / 참조 단어 (%) ↓')]:bar(ax,labs,[100*r[key] for r in rr],label)
 y=np.array([100*r['lexical_recall'] for r in rr]);axes[0].errorbar(range(3),y,yerr=[y-[100*r['low'] for r in rr],[100*r['high'] for r in rr]-y],fmt='none',ecolor='#283D4B',capsize=3)
 finish(fig,'c3_format_generalization')
 for key,name in [('D','d_test'),('common','common_test')]:
  rr=[r for r in s[key] if key=='D' or r['condition'].endswith('_unknown')];labs=[r['condition'].replace('_unknown','') for r in rr]
  fig,ax=plt.subplots(figsize=(9.5,4.5));hbars(ax,labs,[100*r['cpwer'] for r in rr],'cpWER (%) ↓',[C[2] if l=='A+S' else C[1] if l=='A+S+L' else C[0] for l in labs],np.array([100*r['low'] for r in rr]),np.array([100*r['high'] for r in rr]));finish(fig,name)
 fig,axes=plt.subplots(1,2,figsize=(10,4));rr=s['D']
 offsets={'None':(7,7),'A':(-25,-12),'S':(7,8),'L':(7,8),'A+S':(-30,-13),'A+L':(8,-10),'S+L':(7,9),'A+S+L':(8,7)}
 for r,col in zip(rr,C):
  for ax,x,y in [(axes[0],100*r['damage'],100*r['recovery']),(axes[1],r['seconds'],100*r['cpwer'])]:ax.scatter(x,y,color=col,s=45,edgecolors='white',linewidth=.5,zorder=3);ax.annotate(r['condition'],(x,y),xytext=offsets[r['condition']],textcoords='offset points',fontsize=8)
 for ax in axes:ax.grid();ax.margins(.2)
 axes[0].set(xlabel='기존 성공 발화의 손상률 (%) ↓',ylabel='기존 실패 발화의 복구율 (%) ↑');axes[1].set(xlabel='구간당 기록된 처리 시간 (s)',ylabel='cpWER (%) ↓');finish(fig,'recovery_damage_cost')

def remaining(data):
 paired=read(OFF/'tse_paired_subgroups.json');rr=[r for r in paired if r['factor']!='all'];fig,ax=plt.subplots(figsize=(9.5,4.6));v=np.array([100*r['mean'] for r in rr]);b=np.array([r['ci95'] for r in rr])*100
 ax.errorbar(v,range(len(rr)),xerr=[v-b[:,0],b[:,1]-v],fmt='o',capsize=3,color=C[0]);ax.set(yticks=range(len(rr)),yticklabels=[{'K':'화자 수 K','SIR':'SIR (dB)','enrollment_seconds':'등록 길이 (s)'}[r['factor']]+' = '+r['value'] for r in rr],xlabel='SpeakerBeam − 분리 출력 선택: WER 차이 (pp)');ax.invert_yaxis();ax.axvline(0,color='#667582',ls='--',lw=.9);ax.grid(axis='x');save(fig,'tse_corrected_intervals',source=str(OFF/'tse_paired_subgroups.json'))
 corrected=[read(p) for p in (OLD/'tse_amplitude_correction').glob('*/result.json')];methods=['speakerbeam','blind_css_enrollment_selection'];names=['SpeakerBeam','분리 후 등록 음색 선택'];fig,axes=plt.subplots(1,2,figsize=(10,3.8))
 for ax,m,label in zip(axes,methods,names):
  for present,lab in [(True,'대상 존재'),(False,'대상 부재')]:
   vals=np.sort([r['metrics'][m]['projected_output_input_power_db'] for r in corrected if r['target_present']==present]);vals=vals[np.isfinite(vals)];ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',label=lab)
  ax.set(title=label,xlabel='혼합 신호 투영 전력비 (dB)',ylabel='누적 비율',ylim=(0,1.03));ax.grid();ax.legend()
 save(fig,'tse_absence_scores',caption='누적 분포(CDF). −50 dB 미만을 포함하여 전체 유한값을 표시한다. 표본 분포이며 고정 운용 기준의 성능이 아니다.',source='tse_amplitude_correction/*/result.json')
 unknown=readcsv(OFF/'unknown_speaker_detection.csv');fig,axes=plt.subplots(1,2,figsize=(10,3.8))
 for ax,src,title in zip(axes,['clean_identity','wolf_identity'],['LibriSpeech clean','WOLF · 사람 정답 미확인']):
  for n in [2,4,6,8,10]:
   rr=sorted([r for r in unknown if r['source']==src and r['N']==n],key=lambda r:r['duration']);ax.plot([r['duration'] for r in rr],[r['eer']*100 for r in rr],'-o',label=f'N = {n}')
  ax.set(title=title,xlabel='질의 음성 길이 (s)',ylabel='미등록 화자 검출 EER (%) ↓');ax.grid();ax.legend(ncol=2)
 save(fig,'unknown_speaker_detection',source=str(OFF/'unknown_speaker_detection.csv'))
 fig,axes=plt.subplots(1,3,figsize=(11.6,3.6))
 for ax,key,xlab in zip(axes,['N','imposed_overlap','duration'],['등록 후보 수 N','설정 겹침 비율','음성 길이 (s)']):
  for k in [1,2,3]:
   rr=[r for r in data['clean_identity'] if r['K']==k];xs=sorted(set(r[key] for r in rr));ax.plot(xs,[mean([r for r in rr if r[key]==x],'eer',100) for x in xs],'-o',label=f'K = {k}')
  ax.set(xlabel=xlab,ylabel='평균 EER (%) ↓');ax.grid()
 axes[-1].legend();save(fig,'identity_grid',source='recovery_20261116/report/clean_identity.csv')
 fig,ax=plt.subplots(figsize=(9.5,3.8));rows=data['fusion'];conditions=['None','A','S','L','A+S','A+L','S+L','A+S+L']
 for c,col in zip(conditions,C):
  rr=[r for r in rows if r['condition']==c];x=mean(rr,'seconds');y=mean(rr,'conditional_recovery',100);damage=mean(rr,'damage_rate');ax.scatter(x,y,s=35+400*damage,color=col,edgecolor='white');ax.annotate(c,(x,y),xytext=(7,7),textcoords='offset points',fontsize=8)
 ax.set(xlabel='구간당 기록된 처리 시간 (s)',ylabel='기존 실패 발화 복구율 (%) ↑');ax.grid();save(fig,'historical_tradeoff',source='recovery_20261116/report/fusion.csv')
 tracking=readcsv(OLD/'tracking/metrics.csv');fig,axes=plt.subplots(1,4,figsize=(12,3.2),sharey=True)
 mats=[]
 for m in ['raw_unknown','P_unknown','Q7_unknown','Q16_unknown']:
  mats.append(np.array([[mean([r for r in tracking if r['family']=='angle_similarity' and r['motion']=='static' and r['method']==m and r['similarity_stratum']==s and r['angle']==a],'der',100) for a in [36,72,108,144,180]] for s in range(5)]))
 for ax,mat,label in zip(axes,mats,['원음 + 음색','분리 + 음색 (P)','방향 + 음색 (Q7)','방향 + 음색 (Q16)']):
  im=ax.imshow(mat,cmap='YlGnBu',vmin=0,vmax=max(np.nanmax(m) for m in mats),aspect='auto');ax.set(title=label,xticks=range(5),xticklabels=[36,72,108,144,180],xlabel='음원 간 각도 (°)',yticks=range(5),yticklabels=['Q1','Q2','Q3','Q4','Q5']);ax.grid(False)
  for (y,x),val in np.ndenumerate(mat):ax.text(x,y,f'{val:.0f}',ha='center',va='center',fontsize=8,color='white' if val>65 else '#213F52')
 axes[0].set_ylabel('음색 유사도 분위');fig.subplots_adjust(left=.06,right=.88,top=.81,bottom=.22,wspace=.17);cax=fig.add_axes([.90,.23,.014,.55]);fig.colorbar(im,cax=cax,label='DER (%)');fig._manual_layout=True;save(fig,'tracking_heatmap',source='tracking/metrics.csv')
 fig,axes=plt.subplots(1,3,figsize=(11.6,3.7));geo=list((OLD/'geometry_simulation').glob('*/result.json'))
 for ax,d in zip(axes,[.3,1,2]):
  mat=np.zeros((10,10))
  for p in geo:
   r=read(p)
   if r['case']['motion']!='static' or r['case']['distance']!=d:continue
   tr=np.load(p.parent/'trajectories.npz');est=tr['plane_wave_framewise'][tr['active'].astype(bool)];ix=np.rint(est/36).astype(int)%10;mat[int(r['case']['angle'])//36]+=np.bincount(ix,minlength=10)
  mat=np.divide(mat,mat.sum(1,keepdims=True),out=np.zeros_like(mat),where=mat.sum(1,keepdims=True)>0)
  im=ax.imshow(mat,cmap='Blues',vmin=0,vmax=1);ax.set(title=f'합성 거리 {d:g} m',xticks=range(0,10,2),xticklabels=np.arange(0,360,72),yticks=range(0,10,2),yticklabels=np.arange(0,360,72),xlabel='추정 방위각 (°)',ylabel='생성 방위각 (°)');ax.grid(False)
 fig.subplots_adjust(left=.06,right=.88,top=.81,bottom=.22,wspace=.25);cax=fig.add_axes([.91,.23,.013,.55]);fig.colorbar(im,cax=cax,label='정답 각도별 비율');fig._manual_layout=True;save(fig,'geometry_confusion',source='geometry_simulation/*/trajectories.npz')
 for name,folder in [('fixed_layout_channels',OLD/'fixed_layout_features'),('saved_recording_channels',ROOT/'results/offline_completion_20261116/saved_recording_features')]:
  rr=sorted([read(p) for p in folder.glob('device_*/result.json')],key=lambda r:r['device_index']);fig,axes=plt.subplots(1,3,figsize=(12,4.4));assert len(rr)==10
  mats=[20*np.log10(np.maximum([r['channel_rms'] for r in rr],1e-12)),np.array([r['gcc_lags_samples'][2] for r in rr]),np.array([r['heldout_weighted_ipd_cosine'] for r in rr])]
  for ax,mat,title,cmap in zip(axes,mats,['PCM RMS (dBFS)','GCC 지연 (sample)','반복 간 IPD cosine'],['viridis','RdBu_r','viridis']):
   im=ax.imshow(mat,aspect='auto',cmap=cmap);ax.set(title=title,xlabel='PCM 채널 (0 기준)',yticks=range(10),yticklabels=[str(r['device_index'])+(' ?' if not r['sequential_source_detected'] else '') for r in rr],xticks=range(0,mat.shape[1],3),xticklabels=list(range(0 if mat.shape[1]==16 else 1,16,3)));fig.colorbar(im,ax=ax,pad=.03,shrink=.85);ax.grid(False)
  axes[0].set_ylabel('USB 열거 번호 · ? = 음원 도착 미확인');save(fig,name,source=str(folder))
 fixed_layout_diagram()

def box(ax,x,y,w,h,text,color=C[0],fill=True,fontsize=11):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.08',facecolor=to_rgba(color,.07) if fill else 'white',edgecolor=color,linewidth=1))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,color='#203B4B',linespacing=1.7)
def arrow(ax,x1,y1,x2,y2,color='#657988',style='-'):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,lw=1.1,color=color,linestyle=style,connectionstyle='arc3'))
def canvas(w=11,h=5):
 fig,ax=plt.subplots(figsize=(w,h));ax.set(xlim=(0,11),ylim=(0,5));ax.axis('off');return fig,ax
def fixed_layout_diagram():
 fig,ax=canvas(10,4.8);box(ax,3.1,3.35,4.8,1.0,'발표 구역 · 음원 2개',C[1]);box(ax,4.95,2.4,1.1,.8,'UMA-16',C[0],fontsize=10)
 pts=[(3,2.2),(4,1.7),(6.3,1.6),(7.7,2.2),(8.7,2.9),(1.4,.7),(3.1,.3),(9.3,.9)]
 for i,(x,y) in enumerate(pts):ax.add_patch(Circle((x,y),.19,color=C[0],alpha=.75))
 ax.text(5.5,.45,'뒤쪽 불규칙한 두 줄 · 음원 8개',ha='center',fontsize=11)
 ax.text(.25,4.9,'사용자 제공 배치의 개념도',fontsize=12,fontweight='bold');ax.text(.25,4.58,'축척·각도·높이 미측정 / USB 장치 번호 대응 미확인',fontsize=9,color='#697D88')
 save(fig,'fixed_layout_diagram',source='사용자 제공 2026-11-16 배치 도식',concept=True)

def concepts():
 fig,ax=canvas(11,5)
 ax.text(.1,4.7,'연구 제안  |  화자별 복구 이득과 전환 손상에 기반한 채널 부분집합 선택',fontsize=13,fontweight='bold')
 for i in range(16):
  x=.35+(i%4)*.32;y=2.85-(i//4)*.32;ax.add_patch(Circle((x,y),.105,facecolor=C[0] if i in [0,3,12,15] else '#D6DFE5',edgecolor='white'))
 ax.text(.85,3.45,'고정 UMA-16',ha='center',fontsize=11);ax.text(.85,1.5,'16채널 수집\n물리적 이동 없음',ha='center',fontsize=9,color='#617480')
 box(ax,2.0,2.05,2.05,1.25,'인과적 상태 추정\n겹침 · 화자별 불확실성\n공간 정보 · 연산 예산',C[0],fontsize=10)
 box(ax,4.55,2.05,2.0,1.25,'부분집합 효용 예측\n복구 이득 − 손상 위험\n전환·추론 비용',C[1],fontsize=10)
 box(ax,7.1,2.05,1.55,1.25,'채널 선택\n상태 이전\n공분산 갱신',C[2],fontsize=10)
 box(ax,9.15,2.05,1.6,1.25,'분리 · ASR\n전역 화자 ID\n누가·언제·무엇',C[0],fontsize=10)
 for x1,x2 in [(1.25,2),(4.05,4.55),(6.55,7.1),(8.65,9.15)]:arrow(ax,x1,2.7,x2,2.7)
 ax.plot([9.95,9.95,3,3],[2.05,.85,.85,2.05],color=C[2],lw=1,ls='--');arrow(ax,3,1.3,3,2.05,C[2],'--')
 ax.text(6.5,.98,'과거 출력의 신뢰도·화자 상태만 피드백  /  미래·정답·무료 전채널 ASR 사용 금지',ha='center',fontsize=9,color=C[2])
 ax.text(.15,.2,'제안 구조이며 구현·성능 검증 전. 절감 대상은 선택 이후의 처리 연산이다. ADC·USB 전력 절감은 주장하지 않는다.',fontsize=9,color='#617480')
 save(fig,'proposed_scheduler','제안 시스템 구조',concept=True)
 fig,ax=canvas(11,4.5);ax.text(.15,4.65,'왜 “좋은 마이크 선택”만으로 충분하지 않은가',fontsize=14,fontweight='bold')
 box(ax,.25,2.35,3.1,1.25,'기존 선택 문제\n채널별 SNR · 인식 점수\n음질 / WER ↔ 전송·연산 비용',C[0])
 box(ax,3.95,2.35,3.1,1.25,'제안하는 결정 단위\n화자 × 부분집합 × 전환 상태\n누락 복구와 기존 정답의 보존',C[1])
 box(ax,7.65,2.35,3.1,1.25,'필수 입증\n동일 예산의 최적 고정 배열 대비\n연속 회의에서 화자별 이득',C[2]);arrow(ax,3.35,3,3.95,3);arrow(ax,7.05,3,7.65,3)
 ax.text(1.8,1.65,'이미 알려진 구성요소\nMicRank · PickNet · 비용 인지 선택\n공간 특징 선택 · 화자 친화도 / hysteresis',ha='center',va='center',fontsize=10,color='#5B7180')
 ax.text(5.5,1.65,'검증할 핵심 가설\n큰 음성만 유리한 선택을 줄이고\n부분집합의 상보성과 전환 손상을 예측',ha='center',va='center',fontsize=10,color='#5B7180')
 ax.text(9.2,1.65,'실패할 수 있는 조건\n고정 선택 대비 이득 없음\n선택·전환 비용이 복구 이득을 상쇄',ha='center',va='center',fontsize=10,color='#5B7180')
 ax.text(.25,.35,'선행연구 검토에서 도출한 연구 가설. 신규성의 최종 확정 또는 실험적 우월성 주장이 아니다.',fontsize=9,color='#617480');save(fig,'novelty_problem','선행연구와 제안 문제의 차이',concept=True)
 fig,ax=canvas(11,4.2);ax.text(.15,4.6,'채널 전환의 비용은 선택 연산만이 아니다',fontsize=14,fontweight='bold')
 xs=[.35,2.55,4.75,6.95,9.15];labs=['특징·탐색','정책 결정','상태 이전','분리·빔포밍','전사·화자 할당']
 for x,lab,col in zip(xs,labs,[C[0],C[1],C[1],C[2],C[0]]):box(ax,x,2.4,1.5,1.0,lab,col,fontsize=10)
 for x in xs[:-1]:arrow(ax,x+1.5,2.9,x+2.2,2.9)
 ax.text(5.5,1.65,'총비용 = 탐색 + 정책 + 공분산 준비 + 중복 처리 + 분리 + ASR + 화자 상태 유지',ha='center',fontsize=11)
 ax.text(5.5,.8,'전환 순간의 위험: 음성 절단 · 마스크 불일치 · 공분산 초기화 · 화자 ID 변경',ha='center',fontsize=11,color=C[4]);save(fig,'switching_cost','전환 비용의 측정 범위',concept=True)
 fig,ax=canvas(11,4.5);ax.text(.15,4.65,'연구 진행의 세 관문',fontsize=14,fontweight='bold')
 for x,title,detail,col in [( .3,'01  가능 이득','개발 자료에서 부분집합별 실행\n비용 포함 oracle vs 최적 고정\n시간별 최적 선택의 차이가 있는가?',C[0]),(4,'02  인과적 예측','현재·과거 특징으로 선택\n강한 선택 기준 + 동일 예산\n관측 불가능한 정보를 쓰지 않는가?',C[1]),(7.7,'03  연속 동작','전역 화자 ID · 상태 이전\n미사용 방·화자에서 최종 평가\n전환 손상을 포함해도 유효한가?',C[2])]:
  box(ax,x,2,3,1.7,title+'\n'+detail,col,fontsize=10)
 arrow(ax,3.3,2.8,4,2.8);arrow(ax,7,2.8,7.7,2.8)
 ax.text(5.5,1.15,'관문 1의 이득이 없으면 동적 선택 가설을 중단하고 고정 부분집합·강한 음성 분리기로 전환한다.',ha='center',fontsize=10,color=C[4])
 ax.text(.3,.4,'새 성능 곡선을 가상 수치로 그리지 않았다. 세 관문의 결과는 후속 실험에서 채운다.',fontsize=9,color='#617480');save(fig,'research_gates','연구 진행 및 중단 기준',concept=True)

def overview_effects():
 p=read(EXT/'report/paired_contrasts.json')
 specs=[('D','A','A+S','cpwer','기존 처리: A → A+S'),('D','S','A+S','cpwer','기존 처리: S → A+S'),('D','A+S','A+S+L','cpwer','기존 처리: A+S → A+S+L'),('common','A_unknown','A+S_unknown','cpwer','동일 모델: A → A+S'),('common','A+S_unknown','A+S+L_unknown','cpwer','동일 모델: A+S → A+S+L'),('confidence','before','gated','wder','화자 교정: 교정 전 → 수락 기준')]
 fig,axes=plt.subplots(2,1,figsize=(10,5.8),gridspec_kw={'height_ratios':[3,1.4]})
 for j,(study,left,right,metric,label) in enumerate(specs):
  r=next(r for r in p if (r['study'],r['left'],r['right'],r['metric'])==(study,left,right,metric));ax=axes[0] if j<5 else axes[1];y=j if j<5 else 0;v=100*r['mean'];lo=100*r['low'];hi=100*r['high'];col=C[2] if hi<0 else C[4] if lo>0 else C[0]
  ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=col,capsize=4);ax.text(12.8 if j<5 else .13,y,f'{v:+.2f}  [{lo:+.2f}, {hi:+.2f}]',va='center',fontsize=9,color=col)
 for ax,labs in [(axes[0],[s[-1] for s in specs[:5]]),(axes[1],[specs[-1][-1]])]:ax.set(yticks=range(len(labs)),yticklabels=labs,xlabel='変更後 − 基準の誤り率 (pp)' if False else '변경 후 − 기준 오류율 (pp); 점 = 평균, 선 = 95% CI');ax.invert_yaxis();ax.axvline(0,color='#778995',ls='--',lw=.8);ax.grid(axis='x')
 axes[0].set_xlim(-13,12);axes[1].set_xlim(-.14,.12);axes[1].set_ylim(.5,-.5)
 save(fig,'core_effects','핵심 대응 비교와 불확실성','위: cpWER, 아래: WDER. 자료·지표가 다른 두 패널을 합산하지 않는다. 129개 회의 단위 부트스트랩.','extension_20261116/report/paired_contrasts.json')

if __name__=='__main__':
 data=historical();main_results();remaining(data);concepts();overview_effects()
 dump(OUT/'figures.json',list(ENTRIES.values()))
 dump(OUT/'untranslated_figure_labels.json',sorted(UNTRANSLATED))
 print('TOTAL',len(ENTRIES))
