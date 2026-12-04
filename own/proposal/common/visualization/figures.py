"""Build empirical figures and per-figure numeric source tables and bilingual captions."""
import itertools,os,sys,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import plt,colors,marks,names,save,ROOT
sys.path.insert(0,str(ROOT/'common/evaluation'))
from study import FIG,RID,MODELS,REPORT,out,csv,dump
F=FIG/'main';S=FIG/'supplementary';src=FIG/'source_data';captions={}
def load(i,f):return pd.read_csv(out(i)/f)
def source(slug,frames):
    for name,d in frames.items():csv(d,src/(slug+'_'+name+'.csv'))
def cap(slug,ko,en,obs,limits):
    captions[slug]=dict(korean=ko,english=en,observation=obs,limitations=limits)
def key(fig):
    fig.legend(handles=[Line2D([],[],color=colors[m],marker=marks[m],label=names[m],mec='black',mew=.4) for m in MODELS],loc='upper center',bbox_to_anchor=(.5,1.04),ncol=4,frameon=False,columnspacing=1.8)
def eb(ax,x,y,lo,hi,color,**opt):
    y,lo,hi=[np.asarray(q,float) for q in (y,lo,hi)];ax.vlines(x,lo,hi,color=color,lw=.7);ax.scatter(x,y,color=color,zorder=3,edgecolors='black',linewidths=.4,**opt)
def main1():
    slug='M1_conditions_and_overlap'
    by=load(0,'per_meeting.csv');der=[]
    for (g,m),z in by[by.model.isin(MODELS)].groupby(['group','model']):
        # Use all cohort meetings, including zero-member clusters for each condition.
        z=z.set_index('meeting_id').reindex(sorted(by.meeting_id.unique()),fill_value=0)
        w=np.random.default_rng(20261203).multinomial(len(z),np.full(len(z),1/len(z)),10000);den=w@z.seconds;valid=den>0
        ci=np.quantile(100*(w[valid]@z.der_seconds)/den[valid],[.025,.975]);der.append(dict(group=g,model=m,n=z.n.sum(),der=100*z.der_seconds.sum()/z.seconds.sum(),low=ci[0],high=ci[1]))
    der=pd.DataFrame(der);pairs=load(7,'pairwise.csv');source(slug,{'der':der,'pairs':pairs})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.65),gridspec_kw=dict(width_ratios=[1.1,1]));fig.subplots_adjust(wspace=.37,top=.77,bottom=.25)
    groups=['All','Linguistic Ambiguity (proxy)','Spatial Ambiguity','Short Utterances']
    for i,m in enumerate(MODELS):
        g=der[der.model==m].set_index('group').loc[groups];x=np.arange(4)+(i-1.5)*.19
        ax.bar(x,g.der,.175,color=colors[m],edgecolor='black',linewidth=.5,hatch=['','..','//','xx'][i]);ax.vlines(x,g.low,g.high,lw=.8,color='black')
        for l in [g.low,g.high]:ax.hlines(l,x-.037,x+.037,lw=.7,color='black')
    ax.set(xticks=range(4),xticklabels=['All\n902','Linguistic\n547','Spatial\n107','Short\n164'],ylabel='Oracle-interval DER (%)',ylim=(0,max(60,der.high.max()*1.10)));ax.set_title('(a)  Attribution across conditions',loc='left')
    ab={'Qwen':'Q','Astra':'A','Spatial':'S','Acoustic':'V'}
    for i,r in enumerate(pairs.itertuples()):
        for off,m in [(-.17,r.a),(.17,r.b)]:bx.bar(i+off,r.jaccard,.34,color=colors[m],edgecolor='black',lw=.5)
        bx.vlines(i,r.low,r.high,color='black',lw=.8);bx.hlines([r.low,r.high],i-.09,i+.09,color='black',lw=.7)
    bx.set(xticks=np.arange(6),xticklabels=[ab[a]+'+'+ab[b] for a,b in zip(pairs.a,pairs.b)],ylabel='Error-set Jaccard (%)',ylim=(0,max(pairs.high)*1.11));bx.set_title('(b)  Shared errors among all error cases',loc='left')
    fig.legend(handles=[Patch(facecolor=colors[m],edgecolor='black',lw=.5,hatch=h,label=names[m]) for m,h in zip(MODELS,['','..','//','xx'])],loc='upper center',ncol=4,frameon=False)
    save(fig,F,slug)
    cap(slug,'(a) 평가 발화 수를 조건 아래에 표시했다. 각 회의·조건에서 화자순열을 다시 맞춘 DER이다. (b) Q·A·S·V는 범례 순서다. 분모는 적어도 한 모델이 틀린 발화다. 구간은 회의 bootstrap 95% CI다.','(a) Counts below conditions give utterances. DER uses an optimal mapping within each meeting and condition. (b) Q, A, S and V follow the legend. The denominator is the union of both error sets. Intervals are meeting-bootstrap 95% CIs.','두 언어 모델의 오류가 가장 많이 겹친다. Qwen의 모호 그룹 대 전체 DER 차이는 그룹별 화자 순열로 −4.41%p, 회의 전체 순열을 고정하면 +0.81%p다.','성공적인 검출이 전제된 비중첩 평가. 그룹별 재매핑 효과와 오류 기저율을 고려해야 한다.')
def main2():
    slug='M2_condition_gradients';parts=[load(4,'entropy_bins.csv'),load(5,'angle_bins.csv'),load(6,'duration_bins.csv')]
    source(slug,dict(zip(['entropy','angle','duration'],parts)))
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.6),sharey=True);fig.subplots_adjust(top=.79,bottom=.25,wspace=.17);key(fig)
    labels=[['0–.2','.2–.4','.4–.6','.6–.8','.8–1'],['0–5','5–10','10–15','15–20','20–30','30–45','45–60','60+'],['≤.25','.25–.5','.5–.75','.75–1','1–2','2–4','4+']]
    for ax,part,title,labs in zip(axs,parts,['(a)  Text entropy','(b)  Enrolled separation (°)','(c)  Utterance duration (s)'],labels):
        for j,m in enumerate(MODELS):
            t=part[part.model==m].reset_index(drop=True);ok=t.n.ge(5)&t.meetings.ge(2)
            y=t.sae.where(ok);x=np.arange(len(t))+(j-1.5)*.065
            ax.plot(x,y,lw=.8,color=colors[m],ls=['-','--',':','-.'][j])
            eb(ax,x[ok],t.sae[ok],t.sae_low[ok],t.sae_high[ok],colors[m],marker=marks[m],s=12)
        ax.set(xticks=range(len(labs)),xticklabels=labs,ylim=(0,105),xlim=(-.45,len(labs)-.55));ax.tick_params(axis='x',rotation=48);ax.set_title(title,loc='left')
    axs[0].set_ylabel('Fixed-ID attribution error (%)');save(fig,S,slug)
    cap(slug,'텍스트 엔트로피, 등록 화자의 추정 방향 간격, 원래 발화 길이에 따른 SAE와 회의 bootstrap 95% CI. 5개 미만 발화 또는 2개 미만 회의의 점은 생략했다.','Fixed-ID error by text entropy, enrollment-derived angular separation and natural utterance duration. Bars are 95% meeting-bootstrap CIs. Bins with fewer than five utterances or two meetings are omitted.','음성 단서의 짧은 발화 취약성과 방향 간격에 따른 공간 모델의 비단조적인 변화가 함께 관찰된다.','자연 발화 비교는 관찰 분석이다. 간격은 정답 화자로 조회한 등록 DOA 대리지표이고, 일부 각도 구간에는 소수 회의만 있다.')
def main3():
    slug='M3_conditional_recovery';r=load(7,'recovery.csv');z=json.loads((out(7)/'sv_recovery.json').read_text())
    extra=load(7,'two_acoustic_encoder_joint_errors.csv')
    residual=extra[extra.population.eq('A')&extra.models.eq('ECAPA+Spatial+WeSpeaker')].iloc[0]
    summary={'directed':r,'sv_counts':pd.DataFrame([z]),'second_encoder':extra}
    ext=out(11)/'selective_astra/thirteen_context_contrasts.csv'
    if ext.exists():summary['full_context_diagnostic']=pd.read_csv(ext)
    gates=load(11,'selective_astra/metrics.csv') if (out(11)/'selective_astra/calls_complete.json').exists() else pd.DataFrame()
    if len(gates):
        gates=gates[gates.cohort.eq('official')].set_index('gate').loc[['disagree','uncertain_disagreement']].reset_index()
        summary['actual_gates']=gates
        fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(7.16,2.48),gridspec_kw={'width_ratios':[1.22,.97,.98]})
        fig.subplots_adjust(wspace=.69,top=.80,bottom=.28)
    else:
        fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.75),gridspec_kw={'width_ratios':[1.05,1]})
        fig.subplots_adjust(wspace=.57,top=.79,bottom=.23)
    source(slug,summary)
    a=r.pivot(index='failing',columns='rescue',values='rate').reindex(index=MODELS,columns=MODELS);p=ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for i,j in itertools.product(range(4),repeat=2):
        v=a.iloc[i,j];ax.text(j,i,'—' if np.isnan(v) else f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if v>=66 else 'black')
    ax.set(xticks=range(4),xticklabels=['Qwen','Astra','Spatial','Acoustic'],yticks=range(4),yticklabels=['Qwen','Astra','Spatial','Acoustic'],xlabel='Model used for recovery',ylabel='Model that failed');ax.set_title('(a)  Conditional recovery (%)',loc='left')
    ns=[z[k] for k in ['qwen_only','astra_only','both','neither']]
    left=[residual[k] for k in ['qwen_only','astra_only','both_language','neither_language']]
    y=np.arange(4);palette=[colors['Qwen'],colors['Astra'],'#797079','#b7b7b7']
    if len(gates):
        ax.tick_params(axis='x',labelrotation=28)
        ax.set_xlabel('Alternative model');ax.set_title('(a)  Recovery on errors (%)',loc='left')
        bx.bar(y-.18,ns,.34,color=palette,edgecolor='black',lw=.55)
        bx.bar(y+.18,left,.34,color='white',edgecolor='black',lw=.55,hatch='///')
        bx.set(xticks=y,xticklabels=['Qwen\nonly','Astra\nonly','Both','Neither'],ylabel='Utterances',ylim=(0,max(ns)+1.7))
        bx.set_title('(b)  Ten-turn LLMs',loc='left')
        fig.legend(handles=[Patch(facecolor='#929292',edgecolor='black',label='S + V fail (13)'),Patch(facecolor='white',edgecolor='black',hatch='///',label='Also WeSpeaker (7)')],
                   loc='upper center',bbox_to_anchor=(.5,1.035),frameon=False,ncol=2,columnspacing=.9)
        xpos=np.arange(len(gates))
        cx.axhline(0,color='black',lw=.6)
        cx.bar(xpos,gates.recovered,.48,color=colors['Astra'],edgecolor='black',lw=.55)
        cx.bar(xpos,-gates.introduced,.48,color='#d6c9db',edgecolor='black',lw=.55)
        for i,row in enumerate(gates.itertuples()):
            cx.text(i,row.recovered+.55,f'+{int(row.recovered)}',ha='center',fontsize=7)
            cx.text(i,-row.introduced-.6,f'−{int(row.introduced)}',ha='center',va='top',fontsize=7)
        cx.set(xticks=xpos,xticklabels=['Disagree\n102 calls','Low margin\n74 calls'],ylabel='Fixed (+) / new (−) errors',ylim=(-15,14),xlim=(-.58,1.58))
        cx.set_title('(c)  Actual Astra calls',loc='left')
    else:
        bx.barh(y-.17,ns,.29,color=palette,edgecolor='black',lw=.6)
        bx.barh(y+.17,left,.29,color='white',edgecolor='black',lw=.6,hatch='///')
        bx.set(yticks=y,yticklabels=['Qwen only','Astra only','Both LLMs','Neither LLM'],xlabel='Utterances',xlim=(0,max(ns)+1.1));bx.invert_yaxis()
        for off,nums in [(-.17,ns),(.17,left)]:
            for i,n in enumerate(nums):bx.text(n+.13,i+off,str(n),va='center',fontsize=7)
        bx.set_title('(b)  Ten-turn language recovery',loc='left')
        fig.legend(handles=[Patch(facecolor='#929292',edgecolor='black',label='Spatial + ECAPA fail (13)'),
                            Patch(facecolor='white',edgecolor='black',hatch='///',label='Spatial + ECAPA + WeSpeaker fail (7)')],
                   loc='upper center',bbox_to_anchor=(.69,1.025),frameon=False,ncol=2,columnspacing=1)
    save(fig,F,slug)
    cap(slug,'(a) 각 행의 분모는 첫 모델의 오류 수다. (b) 단색은 Spatial과 ECAPA가 모두 틀린 13개, 빗금은 같은 발화에서 다른 음성 인코더 WeSpeaker까지 틀린 7개다. 네 언어 결과는 각 집합을 분할한다.','(a) Each row is conditional on a failure of the row model. (b) Solid bars partition 13 joint spatial/ECAPA errors by the two language verdicts. Hatched bars show the nested subset of seven that WeSpeaker also missed using the same waveform and enrollment.','공동 오류 13개에서 언어 모델은 5개를 맞혔다. WeSpeaker가 복구한 6개를 제외하면 남은 7개 중 두 언어 모델이 같은 1개를 맞혔다.','정답을 이용한 가능한 복구 수다. S/V 공동 오류 13개에서 기존 10턴 언어 적중 수는 회의 내 추측 대조를 넘지 못했고, 삼중 오류 7개는 별도 일반화 결론을 내리기에 적다.')
    if len(gates):
        cap(slug,'(a) 행에 있는 모델이 실패했을 때 다른 모델이 정답을 맞힌 비율이다. (b) 902개 중 S/V 공동 오류 13개와, 그중 WeSpeaker도 실패한 7개에서 10턴 Qwen·Astra의 정답을 구분한다. (c) 별도 공식 평가 616개에서 S/V 불일치 시 등록 정보로 고른 두 후보를 전체 과거 Astra에 제공했다. 낮은 margin 조건은 개발에서 정했다. 양수는 균등 S/V의 오류를 고친 수, 음수는 정답을 틀리게 바꾼 수다.','(a) Fraction of errors of the row model recovered by the column model. (b) Ten-turn language verdicts on 13 joint spatial and ECAPA errors within the 902 targets, including the seven also missed by WeSpeaker. (c) Actual full-history Astra calls restricted to two S/V candidates on 616 official targets. Positive counts are corrections to uniform S/V, negative counts are newly introduced errors. The margin threshold was fixed on development.','기존 언어 모델이 공동 실패 13개 중 5개를 맞혔다. 실제 불일치 102개에 Astra를 호출하자 균등 S/V 오류 9개를 고치고 11개를 새로 도입했다(순개선 −0.32%p, 회의 95% CI −2.18~1.72).','(a,b)는 정답으로 식별한 오류에서의 잠재 회복이다. (c)는 정답 없이 호출한 별도 정책이다. 문맥 탐색의 34개를 제외한 582개에서도 9복구·10신규였다. 두 LLM의 관련 오류 수가 작아 독립 기여의 일반화는 제한된다.')
def main5():
    slug='M5_predicting_and_recovering_failures'
    a=load(10,'metrics.csv').query("split=='eval'").set_index('model').loc[MODELS].reset_index()
    transport=load(10,'transport_metrics.csv').query("model=='Acoustic'").set_index('dataset').loc[['NOTSOFAR B','NOTSOFAR C new meetings','AMI','ICSI']].reset_index()
    internal=load(11,'policy_metrics.csv').set_index('policy')
    new=load(11,'external_policy_metrics.csv').query("dataset=='NOTSOFAR C'").set_index('policy')
    pairs=[('B · uniform',internal.loc['SV uniform']),('B · adaptive',internal.loc['SV adaptive weight']),
           ('C · uniform',new.loc['SV uniform']),('C · adaptive',new.loc['Portable risk-weighted SV'])]
    gains=pd.DataFrame([dict(label=k,**r.to_dict()) for k,r in pairs])
    sources={'reliability':a,'transport':transport,'independent_fusion':gains}
    risk_file=out(12)/'risk_transfer_contrasts.csv'
    real=pd.read_csv(risk_file) if risk_file.exists() else pd.DataFrame()
    if len(real):
        comparisons=[('Acoustic','uniform_sv'),('Acoustic','acoustic_margin'),('uniform_sv','acoustic_margin')]
        natural=real.query("method=='diarizen' and unit=='meeting'").set_index(['baseline','policy']).loc[comparisons].reset_index()
        sources['detected_segment_policies']=real
        fig,axs=plt.subplots(2,2,figsize=(7.05,3.48))
        fig.subplots_adjust(wspace=.60,hspace=.84,top=.92,bottom=.12)
        ax,bx,cx,dx=axs.flat
        for i,r in enumerate(natural.itertuples()):
            dx.hlines(i,r.low,r.high,color='black',lw=.8)
            dx.scatter(r.der_gain,i,s=21,color=['#536d68','#85506c','#444444'][i],marker=['o','s','D'][i],edgecolor='black',lw=.4,zorder=3)
        dx.axvline(0,color='#777777',ls=':',lw=.8)
        dx.set(yticks=range(3),yticklabels=['Uniform vs. voice','Gate vs. voice','Gate vs. uniform'],
               xlabel='DER reduction (pp)',ylim=(2.55,-.55))
        dx.set_title('(d)  Detected speech · '+str(int(natural.iloc[0].meetings))+' meetings',loc='left')
    else:
        fig,axs=plt.subplots(1,3,figsize=(7.15,2.03),gridspec_kw={'width_ratios':[1,1,1.15]})
        fig.subplots_adjust(wspace=.68,top=.85,bottom=.23)
        ax,bx,cx=axs
    source(slug,sources)
    for y,r in enumerate(a.itertuples()):
        ax.hlines(y,r.auroc_low,r.auroc_high,color='black',lw=.8)
        ax.scatter(r.auroc,y,s=18,color=colors[r.model],marker=marks[r.model],edgecolor='black',lw=.45,zorder=3)
    ax.axvline(.5,color='#777777',ls=':',lw=.8);ax.set(yticks=range(4),yticklabels=MODELS,xlabel='Failure AUROC',xlim=(.29,1.01),ylim=(3.55,-.6));ax.set_title('(a)  Held-out reliability',loc='left')
    for y,r in enumerate(transport.itertuples()):
        bx.hlines(y,r.low,r.high,color='black',lw=.8);bx.scatter(r.auroc,y,s=18,color=colors['Acoustic'],marker='D',edgecolor='black',lw=.45,zorder=3)
    bx.set(yticks=range(4),yticklabels=['B','C-new','AMI','ICSI'],xlabel='Failure AUROC',xlim=(.5,1.01),ylim=(3.55,-.6));bx.set_title('(b)  Acoustic risk transfer',loc='left')
    for y,r in enumerate(gains.itertuples()):
        cx.hlines(y,r.net_low,r.net_high,color='black',lw=.8);cx.scatter(r.net_pp,y,s=18,color='#494949',marker='o' if y%2==0 else 's',zorder=3)
    cx.axvline(0,color='#777777',ls=':',lw=.8);cx.set(yticks=range(4),yticklabels=gains.label,xlabel='Error reduction (pp)',ylim=(3.55,-.6));cx.set_title('(c)  Fusion vs. acoustic only',loc='left')
    save(fig,F,slug)
    cap(slug,'(a) 공식 평가 B의 616개에서 입력 특징 기반 오류 판별. L은 텍스트 특징을 사용했다. (b) NOTSOFAR에서 고정한 길이·상위 cosine·margin 세 특징의 음성 위험 추정기. C-new는 A에서 제외됐던 28회의 329개 발화다. (c) B는 원 위험 모델, C는 이식 가능한 점수 기반 위험 모델을 사용한다. 구간은 회의 95% CI다.','(a) Failure detection on the 616 official B targets using input-only features, including text proxies for the LLMs. (b) A three-feature acoustic risk model frozen on NOTSOFAR and applied unchanged. C-new contains 329 targets from 28 previously excluded meetings. (c) Uniform and risk-weighted fusion relative to acoustic only; B uses the full risk model and C uses the portable model. Bars are meeting-bootstrap 95% CIs.','음성 실패 신호는 AMI·ICSI에서도 남았다. S/V 결합은 새 28회의 329개 발화에서 33개를 순회복했으며, 두 가중 방식의 총 오류 수는 같았다.','B는 화자당 3개, C는 1개 등록이다. C-new 28회의 명단과 9개 방은 B에도 등장했다. 코퍼스별 분모와 오류 기저율이 다르다. 식별 불가 ASR/오디오 오류는 위험특징을 정의할 수 없어 별도 coverage에 포함했다.')
    if len(real):
        r=natural.iloc[1];pair=natural.iloc[2]
        room=real.query("method=='diarizen' and unit=='room' and baseline=='Acoustic' and policy=='acoustic_margin'").iloc[0]
        caption=captions[slug]
        caption['korean']+=f" (d) DiariZen의 실제 검출 {int(r.segments):,}구간에서 동일 구간을 사용했다. Gate는 개발에서 동결한 음성 cosine margin이 작을 때만 공간 점수를 더한다. 회의 단위 95% CI다."
        caption['english']+=f" (d) All three comparisons use the same {int(r.segments):,} DiariZen segments. The gate adds spatial scores only when the endpoint acoustic margin is below its frozen development threshold."
        caption['observation']+=f" 실제 검출 구간에서 게이트는 공간을 {int(r.logical_spatial_calls):,}회 요청해 음성 단독 대비 DER을 {r.der_gain:.2f}%p [{r.low:.2f}, {r.high:.2f}] 줄였다."
        caption['limitations']+=f" 게이트 대 균등 결합 차이는 {pair.der_gain:+.2f}%p [{pair.low:.2f}, {pair.high:.2f}]였다. 게이트 대 음성 단독의 방 {int(room.clusters)}개 기준 세 비교 Holm p={room.holm_three:.3f}. 처리 시간은 이 패널에서 측정하지 않았다."
def main():
    import argparse
    from extended import build
    parser=argparse.ArgumentParser();parser.add_argument('--figure',choices=['M1','M2','M3','M4','M5','M6','S1','S2','S3','S4','S5','S6'])
    selected=parser.parse_args().figure
    for code,plot in [('M1',main1),('M2',main2),('M3',main3),('M5',main5)]:
        if not selected or selected==code:plot()
    build(sys.modules[__name__],selected)
    combined=json.loads((FIG/'captions.json').read_text()) if selected and (FIG/'captions.json').exists() else {}
    dump(combined|captions,FIG/'captions.json')
if __name__=='__main__':main()
