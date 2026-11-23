"""Publication figures from the saved denominators and the preregistered example-selection rule."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from common import OUT,MANIFEST,cohort,save
from scoring import refs
from reference import activity

F=OUT/'figures';F.mkdir(parents=True,exist_ok=True)
COLORS=['#455362','#2375a7','#bd5b22','#007e70','#6b5196']
NAMES={'immediate':'Immediate','acc_acoustic':'Voice · accumulate','acc_spatial':'Space · accumulate','acc_combined':'Both · accumulate','defer_combined':'Both · guarded'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
                     'legend.fontsize':7,'axes.linewidth':.65,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
                     'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.bbox':'tight','svg.hashsalt':'speaker-identity-20261123'})
def export(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(F/(name+'.'+ext),dpi=600,metadata={'Creator':'NOTSOFAR identity sprint'} if ext=='pdf' else None)
    svg=F/(name+'.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)

def identity():
    s=pd.read_csv(OUT/'test_summary.csv');d=s[s.cohort=='extension'].set_index('policy').loc[list(NAMES)]
    fig,axes=plt.subplots(1,3,figsize=(7.45,2.12),sharey=True,layout='constrained')
    for ax,m,title,scale in zip(axes,['first_id_accuracy','recall30','false_new_per_hour'],
                           ['First ID confirmed (%)','Speakers correct by 30 s (%)','Confirmed false NEW / h'],[100,100,1]):
        v=d[m]*scale
        ax.barh(np.arange(len(v)),v,color=COLORS,height=.58,zorder=2)
        high=max(v.max()*1.25,1)
        for y,a in enumerate(v):ax.text(a+.017*high,y,f'{a:.1f}',va='center',fontsize=7)
        ax.set_xlim(0,high);ax.grid(axis='x',color='#d9dde1',linewidth=.6);ax.set_axisbelow(True)
        ax.set_title(title,loc='left',fontweight='bold');ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
    axes[0].set_yticks(range(len(d)),[NAMES[n] for n in d.index]);axes[0].invert_yaxis()
    export(fig,'01_identity_tradeoff')
    d[['first_id_accuracy','recall30','false_new_per_hour','new','birth_correct','eligible30','within30']].to_csv(F/'01_identity_tradeoff.csv')

def verification():
    d=pd.read_csv(OUT/'test_verification_frontier.csv')
    d=d[(d.cohort=='extension')&(d.base=='immediate_at_defer')]
    gpu=pd.read_csv(OUT/'test_separator_metrics_summary.csv');gpu=gpu[gpu.cohort=='extension']
    rows=[]
    for name,label in [('none','No extra'),('fixed_spatial','Fixed · space'),('uncertain_spatial','Uncertain · space'),('uncertain_joint','Uncertain · space + voice')]:
        v=d[d.variant==name].sort_values('milliseconds_per_audio_minute')
        if name=='none':v=v.iloc[:1]
        for a in v.itertuples():rows.append(dict(method=label,cost=a.milliseconds_per_audio_minute,
                    false_h=a.false_new_per_hour,correct=a.birth_correct,precision=a.first_id_accuracy,stride=a.stride))
    for a in gpu.itertuples():
        rows.append(dict(method='Separator · '+a.selection,cost=a.milliseconds_per_audio_minute,false_h=a.false_new_per_hour,
                         correct=a.birth_correct,precision=a.first_id_accuracy,stride=4))
    data=pd.DataFrame(rows);data.to_csv(F/'02_verification_cost.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.25,2.72),layout='constrained')
    marks=['s','o','^','D','P','X']
    for i,(key,g) in enumerate(data.groupby('method',sort=False)):
        for ax,m in zip(axes,['false_h','correct']):
            ax.plot(g.cost,g[m],marker=marks[i],markersize=5.5,color=(COLORS+['#905139'])[i],label=key,
                    markerfacecolor='none' if i%2 else (COLORS+['#905139'])[i],linewidth=1.1)
    for ax,title in zip(axes,['Confirmed false NEW / h','Confirmed first publications (count)']):
        ax.set_title(title,loc='left',fontweight='bold');ax.set_xscale('symlog',linthresh=1);ax.set_xlabel('Extra service time (ms per audio minute)')
        ax.grid(color='#dadee3',linewidth=.55);ax.set_axisbelow(True)
        ax.set_xticks([0,1,10,100,1000],['0','1','10','100','1,000']);ax.set_xlim(-.12,max(data.cost)*1.35)
        ax.ticklabel_format(axis='y',useOffset=False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    export(fig,'02_verification_cost')

def pathways():
    s=pd.read_csv(OUT/'test_failure_pathway_summary.csv')
    s=s[(s.cohort=='extension')&s.mono_missed]
    keys=['no_identified_candidate','all_supported_candidates_deferred','published_identity_incorrect','correct_by_30']
    labels=['No attributed candidate','All attributed candidates deferred','Incorrect ID published','Correct ID by 30 s']
    g=s.pivot_table(index='policy',columns='outcome',values='people',fill_value=0).reindex(list(NAMES))
    g=g.reindex(columns=keys,fill_value=0);g.to_csv(F/'03_overlooked_pathways.csv')
    fig,ax=plt.subplots(figsize=(6.9,2.45),layout='constrained')
    y=np.arange(len(g));left=np.zeros(len(g))
    for j,k in enumerate(keys):
        val=g[k]/g.sum(axis=1)*100
        ax.barh(y,val,left=left,height=.56,label=labels[j],color=['#c9cdd2','#b898c6','#cc7442','#237e77'][j],
                edgecolor='white',linewidth=.5)
        left+=val
    ax.set_xlim(0,100);ax.set_yticks(y,[NAMES[p] for p in g.index]);ax.invert_yaxis()
    ax.set_xlabel('People without a correct mono ID by 30 s (%)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.36),ncol=2,frameon=False)
    export(fig,'03_overlooked_pathways')

def timeline():
    births=pd.read_csv(OUT/'test_births.csv.gz')
    dist=pd.read_csv(OUT/'test_discovery.csv').set_index('session')
    b=births[(births.cohort=='extension')&(births.policy=='immediate')&(births.first_status=='duplicate')].sort_values(['session','block'])
    b=b[b.session.isin(dist.index[dist.secondary>0])]
    if b.empty:sid=sorted(r['session'] for r in cohort('test') if r['cohort']=='extension')[0];t=10
    else:sid=b.iloc[0].session;t=int(b.iloc[0].block)
    r=next(z for z in map(json.loads,MANIFEST.open()) if z['session']==sid and z['dataset']=='notsofar')
    ref=refs(sid);grid,*_=activity(r,len(ref['owner']));lo=max(0,t-9);hi=min(len(grid),lo+25)
    raw=pd.read_csv(OUT/'scored/test'/(sid+'.csv.gz'),keep_default_na=False)
    d=raw[(raw.block>=lo)&(raw.block<hi)&raw.policy.isin(['immediate','defer_combined'])].copy()
    d.to_csv(F/'04_timeline_decisions.csv',index=False)
    fig,(ax,a)=plt.subplots(2,1,figsize=(7.25,3.22),sharex=True,gridspec_kw={'height_ratios':[1,1.2]},layout='constrained')
    people=[];segs=[]
    for k in range(grid.shape[-1]):
        f=grid[lo:hi,:,k].ravel()
        if not f.any():continue
        ix=np.flatnonzero(np.diff(np.r_[False,f,False]))
        for i,j in ix.reshape(-1,2):
            segs.append(dict(person=k,start=lo+i/100,end=lo+j/100))
            ax.barh(len(people),(j-i)/100,left=lo+i/100,color=COLORS[len(people)%5],height=.48)
        people.append(k)
    pd.DataFrame(segs).to_csv(F/'04_timeline_reference.csv',index=False)
    ax.set_yticks(range(len(people)),[f'Speaker {k+1}' for k in people]);ax.invert_yaxis()
    ax.set_title(f'{sid}   ·   Reference activity',loc='left',fontweight='bold')
    lanes=[('immediate',0,'Immediate · primary'),('immediate',1,'Immediate · auxiliary'),
           ('defer_combined',0,'Guarded · primary'),('defer_combined',1,'Guarded · auxiliary')]
    for y,(p,j,label) in enumerate(lanes):
        a.axhline(y,color='#e1e3e6',lw=.7)
        for e in d[(d.policy==p)&(d.branch==j)].itertuples():
            x=e.block+.5
            if e.action=='DEFER':a.plot(x,y,'x',color='#8d949b',ms=4)
            else:
                color=COLORS[e.track%len(COLORS)]
                a.scatter(x,y,s=37 if e.action=='NEW' else 15,marker='D' if e.action=='NEW' else 'o',color=color,zorder=3)
                if e.action=='NEW':a.text(x,y-.22,f'ID {e.track}',fontsize=6.4,ha='center')
    a.set_ylim(3.5,-.75);a.set_yticks(range(4),[l[2] for l in lanes]);a.set_xlim(lo,hi);a.set_xlabel('Meeting time (s)')
    for axis in [ax,a]:axis.axvspan(t,t+1,color='#e8ac51',alpha=.18,zorder=0)
    handles=[Line2D([],[],color='#424950',marker=m,linestyle='none',label=l) for m,l in [('D','New ID'),('o','Reuse'),('x','Defer')]]
    a.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.32),ncol=3,frameon=False)
    save(F/'04_selection.json',dict(session=sid,duplicate_block=t,start=lo,end=hi,selection='First lexicographic extension session with an immediate duplicate and any auxiliary proposal. Earliest duplicate.'))
    export(fig,'04_speaker_timeline')

def spatial_evidence():
    gallery=pd.read_csv(OUT/'test_gallery_controls.csv')
    gallery=gallery[(gallery.cohort=='extension')&(gallery.branch=='all')].set_index('score')
    methods=['acoustic_score','spatial_score','combined_score']
    g=gallery.loc[methods]
    c=pd.read_csv(OUT/'test_control_summary.csv')
    c=c[(c.cohort=='extension')&(c.relative_db==0)].copy()
    policies=['acc_acoustic','acc_spatial','acc_combined','defer_combined']
    c=c[c.policy.isin(policies)]
    c['percent']=100*c.returned_correct/c.enrolled_before_return
    fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.6),layout='constrained',gridspec_kw={'width_ratios':[.85,1.25]})
    y=np.arange(3);x=g.within_panel_auc.to_numpy()
    a.barh(y,x-.5,left=.5,color=[COLORS[1],COLORS[2],COLORS[3]],height=.55)
    a.set_xlim(.5,.8);a.set_yticks(y,['Voice','Space','Both']);a.invert_yaxis();a.set_xlabel('Within-panel AUROC')
    a.set_title('Known vs. unregistered',loc='left',fontweight='bold')
    for i,v in enumerate(x):a.text(v+.006,i,f'{v:.3f}',va='center',fontsize=7)
    vals=c.pivot(index='policy',columns='condition',values='percent').loc[policies]
    y=np.arange(4)
    for i,(key,label,col) in enumerate([('stable','Stationary',COLORS[3]),('rotated_return','Rotated 120°',COLORS[2])]):
        b.barh(y+(i-.5)*.32,vals[key],height=.3,label=label,color=col)
    b.set_xlim(0,105);b.set_yticks(y,['Voice','Space','Both','Both · guarded']);b.invert_yaxis();b.set_xlabel('Correct reuse after return (%)')
    b.set_title('Same voice after a 31 s pause',loc='left',fontweight='bold')
    b.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.34),frameon=False)
    for ax in [a,b]:ax.set_axisbelow(True);ax.grid(axis='x',color='#dde1e4',lw=.55)
    export(fig,'05_voice_and_position')
    g[['known','novel','comparable_panels','matched_pairs','within_panel_auc']].to_csv(F/'05_gallery_auc.csv')
    c[['policy','condition','enrolled_before_return','returned_correct','percent']].to_csv(F/'05_return_reuse.csv',index=False)

def protection():
    rows=[]
    for stage,co,name in [('test','extension','111 evaluation meetings'),('train','official_train_transfer','72 training-split meetings')]:
        t=pd.read_csv(OUT/'protected_primary'/(stage+'_summary.csv'))
        for v in t[t.cohort==co].itertuples():
            if v.policy in ['mono','immediate_matched','guard']:
                rows.append(dict(dataset=name,policy=v.policy,recovered=v.rescued30,eligible=v.overlooked30,
                        extras=v.blocks_with_added_ids_on_correct_singleton,people=v.eligible30))
    d=pd.DataFrame(rows);d.to_csv(F/'06_protected_primary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.6),layout='constrained')
    positions=np.arange(3)
    for ax,key,title in zip(axes,['recovered','extras'],['Additional people correct by 30 s','Correct singleton blocks with an extra ID']):
        for i,(name,v) in enumerate(d.groupby('dataset',sort=False)):
            w=v.set_index('policy').loc[['mono','immediate_matched','guard']]
            vals=w[key].to_numpy();x=positions+(i-.5)*.33
            ax.bar(x,vals,width=.32,color=[COLORS[1],COLORS[2]][i],label=name)
            for j,y in zip(x,vals):ax.annotate(f'{int(y):,}',(j,y),xytext=(0,2),textcoords='offset points',ha='center',fontsize=7)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dde1e4',lw=.55)
        ax.set_title(title,loc='left',fontweight='bold');ax.set_xticks(positions,['Primary only','Add now','Add if confirmed'])
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=2,frameon=False)
    export(fig,'06_protected_primary')

if __name__=='__main__':
    identity();verification();pathways();timeline();spatial_evidence();protection()
