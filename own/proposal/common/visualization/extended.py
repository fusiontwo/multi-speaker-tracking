"""Cross-corpus robustness, measured processing cost and supporting diagnostics."""
import numpy as np
from matplotlib.lines import Line2D
from style import plt,colors,marks,save
def build(f,selected):
    load,source,cap=f.load,f.source,f.cap
    def emit(slug):
        return not selected or slug==selected
    slug='M4_short_speech_across_corpora'
    if emit('M4') or not selected:
        short=load(8,'short_vs_long.csv');x=short[short.model.eq('Acoustic')&short.dataset.isin(['NOTSOFAR A','AMI','ICSI'])].set_index('dataset').loc[['NOTSOFAR A','AMI','ICSI']].reset_index()
        c=load(6,'intervention_summary.csv');c=c[c.kind.eq('crop')]
        source(slug,{'paired_corpora':x,'within_utterance':c})
        fig,(a,b)=plt.subplots(1,2,figsize=(7.05,2.45),gridspec_kw={'width_ratios':[.92,1.2]});fig.subplots_adjust(wspace=.48,top=.83,bottom=.22)
        for j,r in enumerate(x.itertuples()):
            a.hlines(j,r.low,r.high,color='black',lw=.8);a.scatter(r.delta_pp,j,color=colors['Acoustic'],marker='D',s=21,edgecolor='black',lw=.5,zorder=3)
        a.axvline(0,ls=':',color='gray',lw=.75);a.set(yticks=range(3),yticklabels=[f'{r.dataset.replace(" A","")} ({r.meetings})' for r in x.itertuples()],ylim=(2.6,-.55),xlabel='Short minus longer speech (pp)',xlim=(-2,max(x.high)+4));a.set_title('(a)  Acoustic error across corpora',loc='left')
        for m in ['Spatial','Acoustic']:
            g=c[c.model.eq(m)].sort_values('level');xs=np.arange(len(g))
            b.plot(xs,g.sae,color=colors[m],marker=marks[m],ls='--' if m=='Spatial' else '-',mec='black',mew=.4,label=m)
            b.vlines(xs,g.low,g.high,color=colors[m],lw=.7)
        b.set(xticks=range(len(g)),xticklabels=['.25','.5','.75','1','2','4'],ylabel='Attribution error (%)',xlabel='Crop duration (s)',ylim=(0,max(c.high)*1.12));b.set_title('(b)  Crops of the same 175 utterances',loc='left');b.legend(frameon=False)
        save(fig,f.F,slug)
        cap(slug,'(a) ECAPA의 자연 발화 ≤0.75초와 나머지 간 고정 ID 오류율 차이. 괄호는 회의 수다. (b) 37개 회의에서 4초 이상인 같은 발화 175개를 세 위치에서 잘랐다. 구간은 회의 단위 95% CI다.','(a) ECAPA error difference between natural speech ≤0.75 s and longer speech. Parentheses give meeting counts. (b) Three crops at each duration for the same 175 utterances from 37 meetings. Intervals are meeting-bootstrap 95% CIs.','세 코퍼스에서 짧은 발화의 음성 오류가 증가했다. 같은 원본의 0.25초 crop에서는 Spatial이, 0.75초에서는 Acoustic이 더 낮은 오류를 보였다.','AMI·ICSI의 녹음 및 경계 정책이 다르다. crop은 4초 이상인 NOTSOFAR 발화에 한정하며 원본 전사는 사용하지 않았다.')
    slug='M6_accuracy_and_channel_cost'
    if emit('M6') or not selected:
        n=load(14,'notsofar_pareto.csv');u=load(14,'pareto.csv')
        contrasts=load(14,'retained_core_contrasts.csv')
        source(slug,{'natural':n,'physical_replay':u,'acquisition':load(14,'causal_policy_metrics.csv'),
                     'paired_recovery':contrasts,'conditional_cost':load(14,'retained_core_conditional_cost.csv')})
        fig,(a,b,c)=plt.subplots(1,3,figsize=(7.16,2.56),gridspec_kw={'width_ratios':[1.14,.94,1.]})
        fig.subplots_adjust(wspace=.52,top=.77,bottom=.23)
        fixed=n[n.policy.str.fullmatch(r'\d+ distributed')].sort_values('channels')
        rand=n[n.policy.str.contains('random')].drop_duplicates(['cpu_ms','sae'])
        a.scatter(rand.cpu_ms,rand.sae,color='#b8b8b8',marker='x',s=14,linewidths=.8,label='Fixed random')
        a.plot(fixed.cpu_ms,fixed.sae,'^-',color=colors['Spatial'],mec='black',mew=.5,label='Fixed distributed')
        for r in fixed.itertuples():a.annotate(str(int(r.channels)),(r.cpu_ms,r.sae),xytext=(1,5),textcoords='offset points',fontsize=7)
        ada=n[n.policy.str.startswith('Adaptive')].drop_duplicates(['sae','channels']).sort_values('channels')
        a.plot(ada.cpu_ms,ada.sae,'s--',color='#8b4764',mec='black',mew=.4,label='Margin fallback')
        a.set(xlabel='CPU time / utterance (ms)',ylabel='Attribution error (%)',ylim=(0,min(100,n.sae.max()*1.10)));a.set_title('(a)  Recorded meetings',loc='left')
        pair=contrasts.set_index(['baseline','policy']).loc[[('retained4','matched_buffer'),('fixed6','retained4')]].reset_index()
        b.axhline(0,color='gray',linestyle=':',lw=.8)
        for j,r in enumerate(pair.itertuples()):
            b.vlines(j,r.low,r.high,color='black',lw=.8)
            b.scatter(j,r.net_pp,marker=['o','s'][j],color=['#8b4764',colors['Spatial']][j],s=24,edgecolor='black',lw=.5,zorder=3)
        b.set(xlim=(-.55,1.55),ylim=(-14,7),xticks=[0,1],xticklabels=['7 vs. 4 ch.\nhistory','4 ch. history\nvs. fixed 6'],ylabel='Paired error reduction (pp)')
        b.set_title('(b)  Causal channel access',loc='left')
        d=u[u.method.str.fullmatch(r'\d+ distributed')].sort_values('mean_channels')
        c.plot(d.mean_channels,d.mean_cpu_ms,'^-',color=colors['Spatial'],mec='black',mew=.5)
        c.set(xticks=d.mean_channels,yscale='log',ylabel='CPU time / window (ms, log)',xlabel='Processed channels');c.set_title('(c)  Physical UMA-16 replay',loc='left')
        c.text(.04,.95,'0/402 errors at every\nchannel count shown',ha='left',va='top',transform=c.transAxes,fontsize=7.2)
        fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
        save(fig,f.F,slug)
        cap(slug,'(a) 공식 평가 34개 회의 616발화에서 채널 수(숫자), 배열, 추가처리 정책을 비교했다. (b) 첫 0.25초로 결정한 동일한 394번의 추가 채널 요청에서 기존 4채널의 전체 신호를 보존했다. 왼쪽은 새 3채널의 과거까지 저장한 효과, 오른쪽은 기존 4채널의 과거만 갖는 정책과 고정 6채널의 차이다. 양수는 첫 정책의 오류 감소이며 구간은 회의별 짝지은 95% CI다. (c) 실물 UMA-16 A2는 고정 좌석을 제공했다. (a,c)의 시간은 워밍업 후 세 번의 중앙값을 창별 평균했다.','(a) Measured cost and error on 616 targets from 34 meetings. Numbers mark channel counts. (b) The same 0.25 s gate requested three extra channels 394 times. The four original channels retain all past frames in both arms. The left point isolates history of the three extra channels. The right compares four-channel history against continuous fixed six. Positive values favor the first policy. Intervals are paired meeting-bootstrap 95% CIs. (c) Physical UMA-16 A2 replay with calibrated seats. Panels (a,c) average the median of three warmed runs per window.','같은 4채널 기록에 추가 3채널의 과거 신호를 제공하면 17개를 복구하고 2개를 새로 틀렸다. 4채널 기록만 보존한 정책은 고정 6채널보다 43개를 더 틀렸다. 고정 좌석 UMA 재생에서는 분산 2~16채널의 오류가 모두 0이었다.','채널 활성화·20 ms 전환은 저장된 녹음에서 소프트웨어로 모사했다. UMA 패널은 단일 원 콘텐츠의 재생이다. 물리적 전력과 USB 전송량은 측정하지 않았다.')
    slug='S1_enrollment_dose'
    if emit('S1') or not selected:
        x=load(2,'sv_summary.csv');coverage=load(2,'coverage.csv');tables={'accuracy':x,'coverage':coverage}
        ready=(f.out(2)/'astra_dose/calls_complete.json').exists() and (f.out(2)/'astra_dose/local_4b-control_complete.json').exists()
        if ready:
            a=load(2,'astra_dose/metrics.csv').query("split=='eval_set'").set_index('model')
            q=load(2,'astra_dose/local_metrics.csv').query("split=='eval_set' and checkpoint=='4b-control'").iloc[0]
            effects=[('Qwen 4B',q.gain,q.low,q.high,'Qwen')]+[(m,a.loc[m,'gain_pp'],a.loc[m,'low'],a.loc[m,'high'],m) for m in ['Astra','Spatial','Acoustic']]
            tables['official_one_to_three']=a.reset_index();tables['qwen4q_official']=q.to_frame().T
            fig,axs=plt.subplots(1,3,figsize=(7.16,2.33),gridspec_kw={'width_ratios':[1.02,1.,1.12]})
            axs[1].sharey(axs[0]);axs[1].tick_params(labelleft=False)
            fig.subplots_adjust(top=.75,bottom=.25,wspace=.54)
            cx=axs[2];cx.axvline(0,color='#777777',ls=':',lw=.8)
            for i,(label,point,lo,hi,model) in enumerate(effects):
                cx.hlines(i,lo,hi,lw=.8,color='black')
                cx.scatter(point,i,color=colors[model],marker=marks[model],s=18,edgecolor='black',lw=.4,zorder=3)
            cx.set(yticks=range(4),yticklabels=[r[0] for r in effects],ylim=(3.55,-.55),xlabel='Error reduction (pp)')
            cx.set_title('(c)  One to three references',loc='left')
        else:
            fig,axs=plt.subplots(1,2,figsize=(6.7,2.35),sharey=True);fig.subplots_adjust(top=.78,bottom=.24,wspace=.2)
        source(slug,tables)
        for ax,axis,levels,title in zip(axs,['count','seconds'],[['1','2','3','5','10','all'],['1','3','5','10','20']],['(a)  Number of references','(b)  Seconds per speaker']):
            for m in ['Spatial','Acoustic']:
                g=x[(x.axis==axis)&(x.model==m)].copy();g['dose']=g.dose.astype(str);g=g.set_index('dose').reindex(levels);xx=np.arange(len(g))
                ax.plot(xx,g.sae,ls='-' if m=='Acoustic' else '--',marker=marks[m],color=colors[m],mec='black',mew=.4,label=m)
                ax.vlines(xx,g.low,g.high,color=colors[m],lw=.65)
            counts=coverage[coverage.axis.eq(axis)&coverage.covered].drop_duplicates(['meeting_id','dose']).groupby('dose').n.sum();counts.index=counts.index.astype(str)
            ax.set(xticks=range(len(levels)),xticklabels=[f'{k}\n{int(counts.get(k,0))}' for k in levels],xlabel='Dose / eligible utterances');ax.set_title(title,loc='left')
        axs[0].set_ylabel('Attribution error (%)');fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
        save(fig,f.S,slug);cap(slug,'같은 시드의 등록 ID를 사용한 S/V 결과. 눈금 아래 숫자는 해당 용량에서 평가 가능한 발화 수다.','Spatial and acoustic attribution using the same enrollment references by seed. Counts under the doses give eligible utterances.','등록 예시 수와 시간이 늘면서 음성 오류가 감소한다.','초 기준은 확보 가능한 회의가 달라진다. 모든 용량의 공통 표본 및 언어 결과는 별도 표에 기록했다.')
        if ready:
            cap(slug,'(a,b) 같은 ID와 시드로 선택한 공간·음성 등록 결과이며 눈금 아래는 각 용량의 평가 발화 수다. (c) 공식 34회에서 1개씩 고정한 대상에 같은 10턴을 주고 화자당 등록을 1개에서 3개로 늘렸다. Qwen 4B Q4와 Astra, 두 신호 모델에 같은 두 시드의 등록 ID를 사용했다. 양수는 3개 등록의 이득이다. 구간은 회의 95% CI다.','(a,b) Spatial and voice registration using the same example IDs. Counts beneath each dose show eligible targets. (c) One locked target per official meeting, ten past turns, and two matched draws of the same reference IDs for every model. A positive change favors three references over one. Bars are 95% meeting-bootstrap intervals.',f"공식 34개 표적에서 1→3개 등록의 순개선은 Qwen 4B Q4 {q.gain:+.2f}%p, Astra {a.loc['Astra','gain_pp']:+.2f}%p, 공간 {a.loc['Spatial','gain_pp']:+.2f}%p, 음성 {a.loc['Acoustic','gain_pp']:+.2f}%p였다.",'전체 코호트의 초 기준 결과는 등록 가능 범위가 달라진다. 34개 공통 목표는 회의당 한 발화이며, 3개 초과 등록의 언어 결과는 AMI·ICSI 소표본으로 제한된다.')
    slug='S2_matched_context'
    if emit('S2') or not selected:
        import pandas as pd
        from study import cluster
        levels=['ctx0','ctx3','base10','ctx20','ctx30','full']
        raw=load(3,'predictions.csv')
        raw=raw[raw.split.eq('eval_set')&raw.condition.isin(levels)].copy()
        raw['error']=raw.prediction.ne(raw.speaker)|raw.status.ne('ok')
        rows=[]
        for model,group in raw.groupby('model'):
            complete=group.pivot(index=['meeting_id','utterance_id'],columns='condition',values='error').reindex(columns=levels).dropna()
            for cond in levels:
                if complete.empty:continue
                err,lo,hi=cluster(complete.index.to_frame(index=False),complete[cond].astype(int),np.ones(len(complete)))
                rows.append(dict(model=model,condition=cond,n=len(complete),sae=err,low=lo,high=hi))
        x=pd.DataFrame(rows)
        shared=load(3,'context_model_interaction.csv')
        shared=shared[shared.population.eq('eval_set')].set_index('condition').reindex(levels)
        if len(x):
            source(slug,{'official_same_keys':x,'shared_target_changes':shared.reset_index(),'astra_full_panel':load(3,'astra_official_contrasts.csv')})
            fig,(a,b)=plt.subplots(1,2,figsize=(7.18,2.83))
            fig.subplots_adjust(wspace=.46,top=.79,bottom=.22)
            xx=np.arange(6)
            lines=[('Qwen',colors['Qwen'],'o','-'),('Astra',colors['Astra'],'s','--'),('Qwen4Q','#9a7926','D',':')]
            for j,(m,color,mark,line) in enumerate(lines):
                g=x[x.model.eq(m)].set_index('condition').reindex(levels)
                if not g.n.notna().all():continue
                where=xx+(j-1)*.07
                a.vlines(where,g.low,g.high,color=color,lw=.65)
                a.plot(where,g.sae,marker=mark,ls=line,mec='black',mew=.4,color=color,label=f'{m} ({int(g.n.iloc[0])})')
                if j<2 and shared.n.notna().all():
                    name=m.lower();where=xx+(j-.5)*.08
                    b.vlines(where,shared[name+'_low'],shared[name+'_high'],color=color,lw=.65)
                    b.plot(where,shared[name+'_delta_pp'],marker=mark,ls=line,mec='black',mew=.4,color=color)
            for ax in [a,b]:ax.set(xticks=xx,xticklabels=['0','3','10','20','30','All'],xlabel='Prior completed utterances')
            a.set(ylabel='Attribution error (%)',ylim=(0,102));a.set_title('(a)  Held-out targets per model',loc='left')
            b.axhline(0,ls=':',lw=.7,color='gray');b.set(ylabel='Error change from 10 turns (pp)')
            b.set_title(f'(b)  Same {int(shared.n.iloc[0])} targets and texts' if shared.n.notna().all() else '(b)  Common targets',loc='left')
            fig.legend(*a.get_legend_handles_labels(),loc='upper center',frameon=False,ncol=3)
            save(fig,f.S,slug)
            cap(slug,'공식 평가에서 여섯 문맥을 모두 처리한 표적. (a) 모델별 같은 표적의 SAE, 괄호는 표적 수. (b) 두 모델의 실제 입력 해시가 일치하는 표적에서 새 10턴 대조군 대비 SAE 변화. 세로선은 회의 단위 95% CI다.',
                'Official-evaluation targets with all six context conditions. (a) Within-model SAE; legend counts are targets. (b) Change from a fresh ten-turn control on the same inputs for both models. Lines show meeting-bootstrap 95% intervals.',
                '공식 평가 34개 회의에서 Astra의 10턴 오류 15개가 전체 이전 대화에서는 6개로 줄었다.',
                'Astra는 회의당 한 표적이다. 전체 대 10턴의 다섯 비교 Holm p=0.059이며, 서비스 추론은 비결정적이다. 왼쪽의 모델별 표적 집합은 다르다.')
    slug='S3_real_segmentation'
    if emit('S3') or not selected:
        x=load(12,'per_meeting.csv');keys=[('oracle_activity','Acoustic'),('webrtc','Acoustic'),('asr','Acoustic'),('diarizen','Acoustic'),('diarizen_native','Diarizen')]
        common=set.intersection(*(set(x.loc[(x.method==method)&(x.model==model),'meeting_id']) for method,model in keys))
        if len(common)>=2:
            from study import cluster
            import pandas as pd
            vals=[]
            for method,model in keys:
                g=x[(x.method==method)&(x.model==model)&x.meeting_id.isin(common)]
                der,lo,hi=cluster(g,g.der_seconds,g.reference)
                vals.append(dict(method=method,model=model,meetings=len(g),reference_seconds=g.reference.sum(),der=der,low=lo,high=hi,**{col:100*g[col].sum()/g.reference.sum() for col in ['miss','false_alarm','confusion']}))
            v=pd.DataFrame(vals)
            routes=load(12,'real_segmentation_routing.csv')
            effects=routes[routes.policy.eq('duration')&routes.meetings.eq(34)].set_index('method')
            order=[k for k in ['oracle_activity','webrtc','asr','diarizen'] if k in effects.index]
            effects=effects.loc[order].reset_index()
            source(slug,{'decomposition':v,'matched_meetings':x[x.meeting_id.isin(common)],'official_duration_routes':effects})
            fig,(ax,bx)=plt.subplots(1,2,figsize=(7.16,2.60),gridspec_kw={'width_ratios':[1.28,1.]})
            fig.subplots_adjust(top=.76,bottom=.25,wspace=.45)
            top=np.zeros(len(v));pos=np.arange(len(v))
            for field,title,col,hatch in [('miss','Miss','#c3b5a6',''),('false_alarm','False alarm','#bcd3e1','//'),('confusion','Confusion','#786c85','..')]:
                ax.bar(pos,v[field],.65,bottom=top,color=col,edgecolor='black',lw=.5,label=title,hatch=hatch);top+=v[field]
            ax.vlines(pos,v.low,v.high,color='black',lw=.8)
            ax.set(xticks=pos,xticklabels=['Oracle\nactivity','WebRTC','ASR','DiariZen\nregions','DiariZen\nnative'],ylabel='Diarization error (%)',ylim=(0,max(v.high)*1.1));fig.legend(*ax.get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False)
            ax.set_title(f'(a)  Same {len(common)} source meetings',loc='left')
            bx.axhline(0,color='gray',ls=':',lw=.8)
            for i,r in enumerate(effects.itertuples()):
                bx.vlines(i,r.net_low,r.net_high,color='black',lw=.8)
                bx.scatter(i,r.reduction_vs_acoustic_pp,color=colors['Spatial'],edgecolor='black',marker='s',s=17,lw=.5,zorder=3)
            labels={'oracle_activity':'Oracle\nactivity','webrtc':'WebRTC','asr':'ASR','diarizen':'DiariZen'}
            bx.set(xticks=range(len(order)),xticklabels=[labels[k] for k in order],xlim=(-.6,len(order)-.4),
                   ylabel='DER reduction vs. ECAPA (pp)',xlabel='Segment source')
            bx.set_title('(b)  Frozen duration rule · 34 meetings',loc='left')
            save(fig,f.S,slug);cap(slug,f'(a) 모든 분할 방법의 결과가 있는 같은 회의 {len(common)}개에서 등록 후 UEM의 DER을 분해했다. 처음 네 조건은 ECAPA 단일 화자 출력, 마지막은 원 다중 화자 출력이다. (b) 공식 평가 34회에서 개발 회의로 고정한 1초 기준으로 Spatial·ECAPA를 선택한 효과다. 구간은 짝지은 회의 95% CI다.','(a) DER components for '+str(len(common))+' meetings common to all segmenters, scored over the post-enrollment UEM. The first four use single-speaker ECAPA and the last uses native multi-speaker output. (b) Paired DER reduction relative to ECAPA on all 34 official meetings using the one-second routing rule frozen on development. Bars show 95% meeting-bootstrap intervals.','공식 평가에서 WebRTC와 ASR 경계로 바꾸면 1초 길이 정책의 DER 이득이 확인되지 않았다. WebRTC에서는 실제 20 ms 프레임 순서로 모든 라우팅 결정을 재현했다.','Oracle activity도 단일 화자 출력으로 참 중첩의 두 번째 화자를 놓칠 수 있다. ASR 경계는 offline이며 WebRTC의 종점 확정에는 일반적으로 200 ms가 추가된다.')
    slug='S4_risk_and_calibration'
    if emit('S4') or not selected:
        rc=load(10,'risk_coverage.csv').query("split=='eval'");cal=load(10,'calibration.csv').query("split=='eval'")
        source(slug,{'risk_coverage':rc,'calibration':cal})
        fig,a=plt.subplots(figsize=(4.2,2.45));fig.subplots_adjust(top=.80,bottom=.22)
        for m in f.MODELS:
            g=rc[rc.model==m].sort_values('coverage');a.plot(100*g.coverage,100*g.risk,color=colors[m],marker=marks[m],mec='black',mew=.4,ls={'Qwen':'-','Astra':'--','Spatial':':','Acoustic':'-.'}[m],label=m)
        a.set(xlabel='Accepted utterances (%)',ylabel='Error among accepted (%)',ylim=(-2,100));fig.legend(*a.get_legend_handles_labels(),loc='upper center',frameon=False,ncol=4)
        save(fig,f.S,slug);cap(slug,'공식 평가의 사전 예측 실패확률이 낮은 발화부터 받아들이면서 실제 오류율을 표시했다. 별표집 없는 616개 평가 발화다.','Observed error among increasingly large fractions of the 616 official evaluation utterances, accepted in order of predicted risk.','음성 위험 점수가 낮은 발화에서는 오류가 더 적다.','언어 위험 모델은 텍스트 대리지표에 의존한다. calibration bin별 support와 평균 점수는 동봉한 CSV에 있다.')
    slug='S5_noise_and_overlap'
    if emit('S5') or not selected:
        x=load(6,'intervention_summary.csv');source(slug,{'interventions':x[x.kind.isin(['gaussian_snr','overlap_fraction','clean'])]})
        fig,axs=plt.subplots(1,2,figsize=(6.45,2.35),sharey=True);fig.subplots_adjust(top=.76,bottom=.22,wspace=.23)
        for ax,kind,title in zip(axs,['gaussian_snr','overlap_fraction'],['(a)  Added Gaussian noise (dB)','(b)  Added speech overlap (%)']):
            for m in ['Spatial','Acoustic']:
                g=x[(x.kind==kind)&(x.model==m)].sort_values('level');base=x[(x.kind=='clean')&(x.model==m)].iloc[0]
                if kind=='overlap_fraction':
                    xx=np.r_[0,g.level.to_numpy()*100];yy=np.r_[base.sae,g.sae];lo=np.r_[base.low,g.low];hi=np.r_[base.high,g.high]
                else:
                    xx=g.level;yy=g.sae;lo=g.low;hi=g.high
                ax.plot(xx,yy,color=colors[m],marker=marks[m],mec='black',mew=.4,ls='-' if m=='Acoustic' else '--',label=m);ax.vlines(xx,lo,hi,lw=.7,color=colors[m]);ax.set(xticks=xx)
            ax.set_title(title,loc='left')
        axs[0].set_ylabel('Attribution error (%)');fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
        save(fig,f.S,slug);cap(slug,'같은 902개 원음에 설정된 SNR의 잡음 또는 다른 등록 화자의 등전력 음성을 겹쳤다. 목표는 원발화 화자 한 명이다. 구간은 회의 단위 95% CI다.','Gaussian noise at specified SNRs or equal-power speech from another enrolled speaker was added to the same 902 targets. The original single target remains the scoring identity. Intervals resample meetings.','간섭 조건에 따라 두 음향 계열 귀속기의 오류가 달라졌다.','실제 잡음 분포와 자연 중첩률의 추정이 아니다. 이 단일 표적 과제로 다중화자 활동 검출 성능을 측정할 수 없다.')
    slug='S6_measured_routing_cost'
    if emit('S6') and (f.out(14)/'endpoint_benchmark_ready.json').exists():
        metrics=load(14,'endpoint_metrics.csv').set_index('policy')
        names={'spatial':'SRP-PHAT','voice':'ECAPA','duration':'1 s duration rule',
               'margin':'Acoustic margin','uniform':'Uniform S+V'}
        t=metrics.loc[list(names)].reset_index()
        assert t.n.eq(616).all() and t.meetings.eq(34).all()
        tables={'endpoint_metrics':t,'replay_checks':load(14,'endpoint_replay_checks.csv')}
        if (f.out(14)/'equal_budget_fixed_mixtures.csv').exists():
            tables['equal_budget_fixed_mixtures']=load(14,'equal_budget_fixed_mixtures.csv')
        source(slug,tables)
        figure,(left,right)=plt.subplots(1,2,figsize=(6.55,2.13),sharey=True)
        figure.subplots_adjust(left=.19,right=.995,bottom=.24,top=.86,wspace=.19)
        styles=[(colors['Spatial'],'^'),(colors['Acoustic'],'D'),('#424242','o'),('#85506c','s'),('#536d68','P')]
        for ax,col,lo,hi,xlabel,title in [
                (left,'sae','low','high','Attribution error (%)','(a)  Fixed speaker identities'),
                (right,'wall_ms','wall_low','wall_high','Mean wall time per utterance (ms)','(b)  File access to speaker decision')]:
            for i,((color,mark),(_,r)) in enumerate(zip(styles,t.iterrows())):
                ax.hlines(i,r[lo],r[hi],color='black',lw=.8)
                ax.scatter(r[col],i,color=color,marker=mark,s=23,edgecolor='black',lw=.5,zorder=3)
            ax.set(xlim=(0,t[hi].max()*1.05),xlabel=xlabel,yticks=range(len(t)),yticklabels=names.values(),ylim=(len(t)-.45,-.55))
            ax.set_title(title,loc='left')
        save(figure,f.S,slug)
        cap(slug,'공식 평가 34회의 616개 정답 구간에서 실제로 요청된 채널만 읽고 해당 모델만 실행했다. (a) 등록 ID 고정 오류율. (b) 같은 발화에서 세 번 순서를 바꿔 측정한 시간의 중앙값을 발화 전체에 평균했다. 모든 구간은 회의 단위 95% CI다. 모델은 CPU에 미리 올렸다.','Five frozen policies on 616 oracle segments in 34 official evaluation meetings. (a) Fixed-ID attribution error. (b) Mean per-utterance wall time from waveform access to decision, using the median of three randomized warm CPU runs per target. Intervals resample meetings.','1초 규칙은 음성 단독보다 발화당 8.57 ms를 절약했다(95% CI 7.20–10.12). 균등 결합은 18개, 길이 규칙은 20개, 음성 단독은 31개를 틀렸다.','길이와 구간 종료를 알고 처리하는 조건이다. 실제 분할에서는 같은 길이 규칙의 DER 개선이 확인되지 않았다. 같은 평균 시간을 허용한 고정 처리 조합 대비 길이 규칙의 오류 감소는 +1.17%p [−0.62, 3.64]였다. 서비스 대기·마이크 전력은 포함되지 않는다.')
