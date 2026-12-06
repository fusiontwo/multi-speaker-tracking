"""Paper figures from the archived trace re-analysis. Exports the exact plotted rows next to the vectors."""
from shared import *
import numpy as np,pandas as pd
sys.path.insert(0,str(ROOT/'common/visualization'))
from style import plt,colors,save
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
from statistics_revision import fold
OUT=HERE/'figures';TABLE=OUT/'source_data';TABLE.mkdir(parents=True,exist_ok=True)
v,s=colors['Acoustic'],colors['Spatial'];dark='#303030';orange='#B36B21';purple=colors['Astra']
def source(d,name):
    d.to_csv(TABLE/(name+'.csv'),index=False);return d
def read(name):return pd.read_csv(RES/(name+'.csv'))
def scene(n,height=2.15):
    f,axes=plt.subplots(1,n,figsize=(7.05,height),layout='constrained')
    return f,np.atleast_1d(axes)
def title(ax,label):ax.set_title(label,loc='left',pad=5,fontweight='bold')
def zero(ax):ax.axhline(0,c='#555555',lw=.65,zorder=0)
def err(ax,x,g,key,c,marker='o',label=None,line='none',**kw):
    y=g[key].to_numpy();l=g[key+'_lo'].to_numpy();h=g[key+'_hi'].to_numpy()
    ax.errorbar(x,y,yerr=[np.maximum(0,y-l),np.maximum(0,h-y)],color=c,fmt=marker,linestyle=line,markersize=3.6,capsize=2,elinewidth=.7,label=label,**kw)
def legend(ax,**kw):ax.legend(frameon=False,handlelength=1.6,borderpad=.15,labelspacing=.28,**kw)
def figs1():
    f,(a,b)=scene(2)
    d=pd.read_csv(DATA/'condition_summary.csv')
    z=d.query("population=='B controlled' and axis=='crop'").copy();z['seconds']=z.level.astype(float);z=z.sort_values('seconds');source(z,'F1_controlled')
    xs=np.arange(len(z));err(a,xs-.045,z,'v_error',v,'D','Voice','-');err(a,xs+.045,z,'s_error',s,'^','Spatial','--')
    a.set_xticks(xs,['.25','.50','.75','1','2','4']);a.set(xlabel='Audio available per crop (s)',ylabel='Attribution error (%)',ylim=(0,58));legend(a,loc='upper right')
    title(a,'(a)  Same 127 utterances, 26 meetings')
    z=source(pd.read_csv(next((OLD/'source_data').glob('M4*paired_corpora.csv'))),'F1_corpora')
    xs=np.arange(len(z));b.errorbar(xs,z.delta_pp,yerr=[z.delta_pp-z.low,z.high-z.delta_pp],color=v,fmt='D',capsize=3)
    zero(b);b.set_xticks(xs,[f'{n}\n{r.n_short} / {r.n_long}' for n,r in zip(['NOTSOFAR A','AMI','ICSI'],z.itertuples())]);b.set(xlim=(-.5,2.5),ylim=(-2,67),ylabel='Short − longer voice error (pp)',xlabel='Corpus and number of short / longer targets')
    title(b,'(b)  Natural speech, ≤0.75 s vs. >0.75 s')
    save(f,OUT,'F1_duration')
def figs2():
    z=pd.read_csv(DATA/'condition_targets.csv').query("split=='eval_set'").copy()
    desc=[];m=z.speaker.eq(z.Acoustic);n=z.speaker.eq(z.Spatial)
    for short,near in [(True,True),(True,False),(False,True),(False,False)]:
        mask=(z.duration.le(.75)==short)&(z.nearest_enrollment_gap_deg.le(15)==near);g=z[mask]
        r=dict(duration='≤0.75' if short else '>0.75',gap='≤15' if near else '>15',n=len(g),meetings=g.meeting_id.nunique())
        for name,sel in [('both',m&n),('voice',m&~n),('spatial',~m&n),('neither',~m&~n)]:
            r[name],r[name+'_lo'],r[name+'_hi']=fold(g,sel[mask],1);r[name+'_count']=sel[mask].sum()
        desc.append(r)
    rows=source(pd.DataFrame(desc),'F2_disjoint_outcomes')
    f,(a,b)=scene(2,2.65);y=np.arange(len(rows));left=np.zeros(4)
    for name,label,c,h in [('both','Both correct','#F7F7F7',''),('voice','Voice only',v,'//'),('spatial','Spatial only',s,''),('neither','Both wrong','#454545','')]:
        a.barh(y,rows[name],left=left,height=.57,color=c,hatch=h,edgecolor='black',linewidth=.55,label=label)
        left+=rows[name].to_numpy()
    a.set_yticks(y,[f'{r.duration} s, {r.gap}°  ({r.n})' for r in rows.itertuples()]);a.invert_yaxis();a.set_xlim(0,100);a.set_xlabel('Share of targets (%)')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False,handlelength=1.25,columnspacing=.8)
    title(a,'(a)  Joint outcomes, 616 enrolled targets')
    j=source(pd.read_csv(DATA/'condition_joint.csv').query("population=='B official'").copy(),'F2_grid')
    ds=['≤0.5','0.5–0.75','0.75–1','1–2','>2'];gs=['≤15','15–30','30–60','>60'];cm=LinearSegmentedColormap.from_list('s_v',[s,'white',v]);norm=TwoSlopeNorm(0,-55,55)
    for iy,dy in enumerate(ds):
        for ix,gap in enumerate(gs):
            r=j[(j.duration==dy)&(j.gap==gap)].iloc[0];ok=r.n>=20 and r.meetings>=5;bg=cm(norm(np.clip(r.advantage,-55,55))) if ok else '#EFEFEF'
            b.add_patch(Rectangle((ix-.5,iy-.5),1,1,facecolor=bg,edgecolor='white',lw=1))
            lab=f'{r.advantage:+.0f}\n({r.n})' if ok else f'({r.n})'
            b.text(ix,iy,lab,ha='center',va='center',fontsize=7.2,color='black' if ok else '#545454',fontweight='bold' if ok and r.direction_supported_descriptive else 'normal',linespacing=.98)
    b.set(xlim=(-.5,3.5),ylim=(4.5,-.5),xlabel='Nearest registered direction gap (°)',ylabel='Duration (s)');b.set_xticks(range(4),gs);b.set_yticks(range(5),ds);b.tick_params(length=0)
    title(b,'(b)  Voice − spatial accuracy (pp), (n)')
    save(f,OUT,'F2_joint')
def figs3():
    z=source(read('margin_value').query("protocol=='detected'"),'F3_margins')
    f,(a,b)=scene(2,2.35);x=np.arange(len(z))
    for name,c,m,l,dx in [('voice_error',v,'D','Voice error',-.12),('correctable',s,'^','Repaired',0),('damage',orange,'s','Damaged',.12)]:
        err(a,x+dx,z,name,c,m,l)
    a.set_xticks(x,['<.032','.032–\n.097','.097–\n.243','.243–\n.392','≥.392'])
    a.set(xlabel='Voice cosine margin (development cutoffs)',ylabel='Share of active time (%)',ylim=(0,50));legend(a,loc='upper right')
    title(a,'(a)  Failure, repair and damage')
    g=source(read('low_margin_spatial_reliability').query("protocol=='detected'"),'F3_low_margin')
    for i,(sig,t) in enumerate(g.groupby('signal',sort=False)):
        t=t.sort_values('high');err(b,np.array([0,1])+i*2.8,t,'net',[dark,s][i],['o','^'][i]); 
    zero(b);b.set_xticks([0,1,2.8,3.8],['Low','High','Low','High']);b.set(xlim=(-.65,4.45),ylim=(-12,34),ylabel='Net time repaired (pp)')
    b.set_xlabel('Enrolled gap                 Observed margin\nBefore request                 After SRP')
    title(b,'(b)  Same low-voice-margin subset, n = 807')
    save(f,OUT,'F3_recoverability')
def figs4():
    g=read('policy_rates').query("protocol=='detected'");z=source(g,'F4_policies')
    bs=source(read('timing_contrasts'),'F4_cpu')
    f,(a,b,cost)=plt.subplots(1,3,figsize=(7.15,2.45),layout='constrained',gridspec_kw={'width_ratios':[1.27,1.03,.76]})
    for p,c,m,lab,line in [('oracle','#737373','o','Oracle selector',':'),('random','#777777','x','Random','--'),('uncertainty',s,'^','Voice margin','-'),('pre_value_post_veto',v,'D','Pre-call gain','-.')]:
        t=z[(z.method==p)&(z.budget!='published')].sort_values('call_pct');a.plot(t.call_pct,t.der,color=c,marker=m,linestyle=line,label=lab,ms=3)
    t=z.query("method=='uncertainty' and budget=='published'").iloc[0]
    a.scatter([t.call_pct],[t.der],s=34,facecolors='none',edgecolors='black',zorder=6);a.set(xlabel='Detected segments requesting SRP (%)',ylabel='Diarization error rate (%)',ylim=(23.15,25.55),xlim=(-2,102));a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.27),ncol=2,columnspacing=.85,handlelength=1.55)
    title(a,'(a)  Detected segments, n = 3,324')
    t=z[(z.method=='uncertainty')&(z.budget!='published')].sort_values('call_pct')
    b.plot(t.call_pct,t.recovered_s,c=s,marker='^',label='Repaired');b.plot(t.call_pct,t.harmed_s,c=orange,marker='s',ls='--',label='Damaged')
    t=z.query("method=='uncertainty' and budget=='published'").iloc[0];b.axvline(t.call_pct,c=dark,ls=':',lw=.8);b.set(xlabel='Detected segments requesting SRP (%)',ylabel='Fixed-ID speaker activity (s)',xlim=(-2,102),ylim=(0,None))
    legend(b,loc='lower right');title(b,'(b)  Repair and damage')
    cpu=bs.query("sample=='timing_census' and comparator=='uniform'").iloc[0]
    pipeline=source(read('pipeline_cost_scope').query("population=='all 34 official meetings' and method=='census_gate' and comparator=='census_uniform'"),'F4_cost_scope').iloc[0]
    vals=[100-t.call_pct,cpu.cpu_ms_pct_saved,pipeline.whole_cpu_pct_saved]
    lo=[100-t.call_pct_hi,cpu.cpu_ms_pct_saved_lo,pipeline.whole_cpu_pct_saved_lo];hi=[100-t.call_pct_lo,cpu.cpu_ms_pct_saved_hi,pipeline.whole_cpu_pct_saved_hi]
    for i,(val,l,h) in enumerate(zip(vals,lo,hi)):
        cost.errorbar(i,val,yerr=[[val-l],[h-val]],color=[s,dark,dark][i],fmt=['^','o','o'][i],capsize=2)
        label=('{:.1f}', '{:.2f}', '{:.3f}')[i].format(val)
        cost.annotate(label,(i,h),xytext=(0,4),textcoords='offset points',ha='center',fontsize=7.1)
    cost.set_xticks([0,1,2],['SRP\ncalls','Identity\nCPU','Pipeline\nCPU']);cost.set(xlim=(-.43,2.43),ylim=(-2,95),ylabel='Reduction vs. always-on (%)')
    title(cost,'(c)  807 actual requests')
    save(f,OUT,'F4_budget')
def figs5():
    f,(a,b)=scene(2,2.3)
    z=read('crossed_buffer_controls');z=source(z[(z.gate=='legacy')&(z.condition=='all')&(z.fallback=='legacy full-array enrollment')].sort_values('geometry',ascending=False),'F5_matched')
    for i,r in enumerate(z.itertuples()):
        a.plot([0,1],[r.suffix_errors,r.buffered_errors],c=[s,dark][i],marker=['^','o'][i],ls=['--','-'][i],label=['Original 4 ch','Dev-selected 4 ch'][i])
        for x,num in enumerate([r.suffix_errors,r.buffered_errors]):a.annotate(str(num),(x,num),xytext=(3,4),textcoords='offset points',fontsize=7)
    a.set_xticks([0,1],['Future only','Retained history']);a.set(ylabel='Errors out of 616',xlim=(-.19,1.22),ylim=(77,132));legend(a,loc='upper right')
    title(a,'(a)  Same 394 requests and request times')
    z=source(read('channel_delay_common'),'F5_delay');delays=[.125,.25,.5,1.];hist=[0,.125,.25,.5,1.]
    for iy,h in enumerate(hist):
        for ix,d in enumerate(delays):
            g=z[(z.delay==d)&(z.history==h)]
            if g.empty:b.text(ix,iy,'—',ha='center',va='center',color='#999999');continue
            n=int(g.errors.iloc[0]);b.add_patch(Rectangle((ix-.5,iy-.5),1,1,color=plt.cm.Blues(.11+.125*(n-34)),ec='white'));b.text(ix,iy,str(n),ha='center',va='center')
    b.set(xlim=(-.5,3.5),ylim=(4.5,-.5),xlabel='Request delay (ms)',ylabel='History retained (ms)');b.set_xticks(range(4),[125,250,500,1000]);b.set_yticks(range(5),[0,125,250,500,1000]);b.tick_params(length=0)
    title(b,'(b)  Errors on the same 190 eligible targets')
    save(f,OUT,'F5_history')
def figs6():
    z=source(read('stage_performance'),'F6_measured');g=source(read('stage_equal_cpu'),'F6_equal_cpu')
    f,(a,b)=scene(2,2.35)
    fixed=z[z.policy.str.startswith('fixed')].sort_values('core');a.plot(fixed.cpu_ms,fixed.sae,c=dark,marker='s',label='Fixed, dev-selected')
    for r in fixed.itertuples():a.annotate(str(r.core),(r.cpu_ms,r.sae),xytext=(0,5 if r.core!=6 else 6),textcoords='offset points',ha='center',fontsize=7)
    for text,color,marker,lab in [('_suffix',s,'^','Future only'),('_buffer',v,'D','250 ms buffer')]:
        t=z[z.policy.str.endswith(text)];a.scatter(t.cpu_ms,t.sae,color=color,marker=marker,s=18,label=lab,edgecolors='black',linewidths=.3,zorder=3)
    t=z[z.policy.str.startswith('dev_best')];a.scatter(t.cpu_ms,t.sae,facecolor='white',edgecolor=purple,marker='o',s=30,label='Dev-selected route')
    a.set(xlabel='Measured CPU time / target (ms)',ylabel='Attribution error (%)',ylim=(11.1,17.2));legend(a,loc='upper right',fontsize=6.7)
    title(a,'(a)  616 targets, 151 timed × 3 per policy')
    names=['2to7_buffer','4to6_buffer','4to7_buffer','dev_best_under_fixed4','dev_best_under_fixed6']
    t=g.set_index('policy').loc[names].iloc[::-1];y=np.arange(len(t))
    b.axvline(0,c='#555555',ls=':',lw=.8)
    for i,r in enumerate(t.itertuples()):
        c=purple if str(r.Index).startswith('dev_') else v;b.errorbar(r.gain_pp,i,xerr=[[r.gain_pp-r.low],[r.high-r.gain_pp]],fmt='o',color=c,capsize=2,ms=3.5)
    b.set_yticks(y,['Dev route, cap 6','Dev route, cap 4','4→7 buffer','4→6 buffer','2→7 buffer'])
    b.set(xlabel='Accuracy gain vs. equal-CPU fixed mix (pp)',ylim=(-.5,4.5));title(b,'(b)  Paired meeting intervals')
    save(f,OUT,'F6_channel_cost')
def figs7():
    t=source(read('track_binding_rates'),'F7_track_binding')
    d=pd.read_csv(DATA/'capacity_floor.csv');rows=[]
    for key in ['overlap_cardinality_miss','detector_uncovered_speech','fixed_fa','oracle_interval_conf','one_label_per_segment_floor','native_der']:
        a,b,c=fold(d,d[key],d.den);rows.append(dict(component=key,pct=a,low=b,high=c))
    g=source(pd.DataFrame(rows),'F7_floor')
    f=plt.figure(figsize=(7.1,3.55),layout='constrained')
    grid=f.add_gridspec(2,2,height_ratios=[.65,1.55],width_ratios=[1.0,1.08])
    a=f.add_subplot(grid[0,:]);b=f.add_subplot(grid[1,0]);c=f.add_subplot(grid[1,1]);x=0.
    for i,(r,col,l) in enumerate(zip(g.itertuples(),[s,'#ABBFD1','#EEEEEE',orange],['Overlap surplus','Uncovered speech','False alarm','Within-segment identity'])):
        a.barh([0],r.pct,left=x,color=col,edgecolor='black',height=.45,linewidth=.55,label=l)
        if i<2:a.text(x+r.pct/2,0,f'{r.pct:.2f}',ha='center',va='center',color='white' if i==0 else 'black',fontsize=7.6)
        x+=r.pct
    a.text(x+.3,0,f'{x:.2f}%',va='center',fontsize=8)
    a.set(xlim=(0,26),ylim=(-.48,.48),yticks=[],xlabel='Minimum DER with one identity per detected interval (%)')
    a.legend(frameon=False,loc='lower right',bbox_to_anchor=(1.0,1.02),ncol=4,fontsize=7,columnspacing=.68,handlelength=.95)
    title(a,'(a)  NOTSOFAR-1')
    source(read('sparse_track_rates'),'F7_stopping')
    proj=source(read('projection_rates'),'F7_matched_output').set_index('method').loc[['one ID by track evidence','one ID best fixed-ID credit (oracle)','multi']].reset_index()
    for i,row in proj.iterrows():
        err(b,[i],proj.loc[[i]],'fixed_error',[dark,'#888888',v][i],['s','o','D'][i]);b.annotate(f'{row.fixed_error:.2f}%',(i,row.fixed_error_hi),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7.5)
    b.set_xticks(range(3),['One ID by\ntrack votes','Best one ID\n(oracle)','Keep all active\ntrack identities'])
    b.set(ylabel='Fixed-identity time error (%)',ylim=(10,32),xlim=(-.5,2.5))
    title(b,'(b)  Same tracks and same 303 voice calls')
    transport=source(read('transport_output_capacity').query("scope=='primary'"),'F7_cross_corpus')
    corpora=['AMI SDM','AliMeeting ch1','AISHELL-4']
    for delta,col,marker,model in [(-.08,dark,'o','Community-1'),(.08,s,'^','DiariZen v2')]:
        rows=transport[transport.model==model]
        xs=[corpora.index(corpus)+delta for corpus in rows.corpus]
        rate=rows.floor_minus_native
        c.errorbar(xs,rate,yerr=[rate-rows.floor_minus_native_lo,rows.floor_minus_native_hi-rate],color=col,fmt=marker,markersize=3.6,capsize=2,label=model)
    zero(c);c.set_xticks(range(3),['AMI SDM\n(16)','AliMeeting\n(20)','AISHELL-4\n(20)'])
    c.set(xlim=(-.48,2.48),ylim=(min(-3.5,transport.floor_minus_native_lo.min()-1),transport.floor_minus_native_hi.max()+2),ylabel='Single-ID floor − native DER (pp)')
    legend(c,loc='upper right',fontsize=7)
    title(c,'(c)  Other meeting corpora')
    save(f,OUT,'F7_output_capacity')
if __name__=='__main__':
    import argparse
    functions={f'F{i}':fn for i,fn in enumerate((figs1,figs2,figs3,figs4,figs5,figs6,figs7),1)}
    cli=argparse.ArgumentParser();cli.add_argument('--figure',choices=functions)
    selected=cli.parse_args().figure
    for name,fn in functions.items():
        if selected is None or selected==name:fn()
