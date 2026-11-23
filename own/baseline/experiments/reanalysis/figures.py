"""Camera-ready figures from the registered ledgers. Run from the baseline directory."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.signal import stft

from evaluation.io import read_jsonl,load_audio,digest
from experiments.reanalysis.observations import interval,MANIFEST
from experiments.reanalysis.census import OUT,QUAL

F=OUT/'figures'
BLUE='#17638c'; ORANGE='#bb500e'; GREEN='#297d6a'; GREY='#85939c'; DARK='#27343d'
NAMES={'channel1':'Mic 1','spatialnet':'SpatialNet','arraydps':'ArrayDPS','mca':'MC branch','raw':'Mic 0'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#65717a','axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,
                     'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True})


def page(nrows=1,ncols=1,**kw):
    return plt.subplots(nrows,ncols,layout='constrained',**kw)


def save(name,fig,table,caption):
    for ext in ('pdf','svg','png'):
        fig.savefig(F/(name+'.'+ext),dpi=360,bbox_inches='tight',pad_inches=.07)
    table.to_csv(F/(name+'.csv'),index=False)
    (F/(name+'.caption.txt')).write_text(caption+'\n')
    plt.close(fig)


def early(u):
    q=u.query("dataset=='notsofar' and split=='test'")
    v=pd.read_csv(OUT/'failure_strata.csv').query("dataset=='notsofar' and split=='test' and factor=='seconds'").copy()
    fig,ax=page(figsize=(4.6,2.55))
    ax.errorbar(v.level,100*v.rate,yerr=[100*(v.rate-v.low),100*(v.high-v.rate)],fmt='o-',capsize=3,color=BLUE)
    ax.set(xlabel='Total speaking time per speaker in meeting (s)',ylabel='Missed turns (%)',ylim=(0,104))
    ax.grid(axis='y',alpha=.18)
    save('01_duration',fig,v,'Reference turns with less than 5% activity from their globally assigned slot in the local Beyond DER TA. Total time counts the union of each speaker’s activity in the UEM. Intervals resample meetings. NOTSOFAR extended test, 129 meetings.')
    r=pd.read_csv(OUT/'recordings.csv').query("dataset=='notsofar' and split=='test'").copy()
    counts=r.groupby(['total_speakers','first_stop']).size().reset_index(name='meetings')
    counts['signed_error']=counts.first_stop-counts.total_speakers
    fig,ax=page(figsize=(4.65,2.5))
    ax.bar(counts.total_speakers,counts.signed_error,color=[BLUE if x>=0 else ORANGE for x in counts.signed_error])
    for v in counts.itertuples():
        ax.annotate(f'n={v.meetings}',(v.total_speakers,v.signed_error),xytext=(0,4 if v.signed_error>=0 else -14),textcoords='offset points',ha='center',fontsize=7)
    ax.axhline(0,color=DARK,lw=.75);ax.set(xticks=counts.total_speakers,ylim=(-1.65,3.65),xlabel='Reference speakers in meeting',ylabel='Predicted minus reference count')
    save('02_count',fig,counts,'The frozen existence head stopped at six in every NOTSOFAR test meeting. Annotations show meeting counts. Activity thresholding and temporal speaker assignment occur after the count decision.')
    a=pd.read_csv(OUT/'libricss_asr.csv.gz').query("action!='oracle'").copy()
    a['overlap']=pd.cut(a.overlap_ratio.clip(0,1),[-.01,0,.25,.5,.75,1],labels=['0','(0,25]','(25,50]','(50,75]','(75,100]'])
    v=pd.DataFrame([dict(action=k,overlap=str(b),**interval(g,'edits','words')) for (k,b),g in a.groupby(['action','overlap'],observed=True)])
    fig,ax=page(figsize=(4.9,2.75))
    for k,c,lab in [('raw',GREY,'Raw mic 0'),('energy',BLUE,'SpatialNet · energy selection')]:
        g=v[v.action==k];ax.errorbar(g.overlap,100*g.rate,yerr=[100*(g.rate-g.low),100*(g.high-g.rate)],label=lab,color=c,fmt='o-',capsize=2)
    ax.set(xlabel='Fraction of reference turn in overlap (%)',ylabel='Word error rate (%)');ax.grid(axis='y',alpha=.18);ax.legend(fontsize=7)
    save('03_overlap',fig,v,'Micro-averaged WER by measured overlap, matched original ASR and boundaries. A word is the denominator, and 2,000 bootstrap draws resample the nine independent LibriCSS test parents.')
    a=pd.read_csv(OUT/'acoustics/paired.csv')
    f=pd.read_csv(OUT/'feature_overlap.csv')
    fig,axs=page(1,2,figsize=(7.4,2.95))
    for (k,g),c in zip(f.groupby('feature'),[GREY,BLUE,ORANGE,GREEN,'#6d508b']):
        axs[0].plot(g.overlap,100*g.rate,'o-',ms=3,label=k,color=c)
    axs[0].set(xlabel='Reference overlap',ylabel='Speaker ID probe accuracy (%)',title='Meeting identity probe');axs[0].legend(fontsize=6.5,ncol=2)
    groups=['full','remove_ILD','remove_IPD','remove_cross_band','remove_narrow_band']
    g=a[a.roster.eq(2)&a.action.isin(groups)]
    for _,d in g.groupby(['crop','target']):
        axs[1].plot(np.arange(5),d.set_index('action').loc[groups].gain,alpha=.35,color=GREY,lw=.8)
    axs[1].plot(np.arange(5),g.groupby('action').gain.mean().loc[groups],color=BLUE,marker='o',ms=4)
    axs[1].set(xticks=range(5),xticklabels=['Full','−ILD','−IPD','−cross','−narrow'],ylabel='SI-SDR improvement (dB)',title='Frozen SpatialNet interventions');axs[1].axhline(0,color=GREY,lw=.7)
    save('04_features',fig,pd.concat([f.assign(panel='probe'),g.assign(panel='separator')],ignore_index=True),
         'Left: five fixed features with reference solo enrollment on the same 12,778 NOTSOFAR test turns. Right: four target images from two simulated two-speaker crops, with controls switched off only at inference. Thin lines connect the same source. These panels use different endpoints and populations.')
    g=a[a.action.isin(['four','seven'])]
    fig,axs=page(1,2,figsize=(5.8,2.65),sharey=True)
    for (k,d),ax in zip(g.groupby('roster'),axs):
        for _,sub in d.groupby(['crop','target']):
            ax.plot([4,7],sub.set_index('action').loc[['four','seven']].gain,'o-',color=GREY,alpha=.55,ms=3)
        ax.plot([4,7],d.groupby('action').gain.mean().loc[['four','seven']],'o-',color=ORANGE,lw=2)
        ax.axhline(0,color=DARK,lw=.6);ax.set(xticks=[4,7],xlim=(3.6,7.4),xlabel='Channels in same array',title=f'{k} reference talkers')
    axs[0].set_ylabel('ArrayDPS SI-SDR gain (dB)')
    save('05_channels',fig,g,'Same 400-step release sampler, mixture and oracle speaker count, evaluated against early microphone-zero source images. Each grey line follows one reference source. Orange is the source mean. Five crops originate in three simulated validation scenes.')
    misses=q[q.utterance_miss]
    v=misses.actionability.value_counts().rename_axis('condition').reset_index(name='turns')
    labels={'other slot covers half; identity oracle':'One slot covers ≥50%', 'fragmented across slots; stitching needed':'Only union covers ≥50%',
            'known identity; more activity needed':'Mapped ID, timing missing','no session match; new identity and activity needed':'Unmapped ID, timing missing'}
    fig,ax=page(figsize=(5.7,2.4));ax.barh(range(len(v)),v.turns,color=[BLUE,GREY,GREEN,ORANGE]);ax.set_yticks(range(len(v)),[labels[x] for x in v.condition])
    for i,n in enumerate(v.turns):ax.annotate(f'{n:,}',(n,i),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
    ax.invert_yaxis();ax.set(xlim=(0,max(v.turns)*1.14),xlabel='Missed reference turns (count)')
    save('08_actionability',fig,v,'NOTSOFAR test. Among severe globally mapped activity misses, does a single predicted slot already cover half the turn? A competing speaker can satisfy this timing test. Correct identity, target direction and safe reassignment require additional evidence.')
    case(q)


def case(q):
    # Deterministic single example: earliest >1 s missed reappearing target with overlap in the first eligible meeting.
    row=q[q.utterance_miss & q.gap.ge(30)& q.duration.between(1,4)&q.overlap_ratio.gt(0)].sort_values(['session','start']).iloc[0]
    s=next(v for v in read_jsonl(MANIFEST) if v['dataset']=='notsofar' and v['session']==row.session)
    r=next(v for v in s['recordings'] if v['recording']==row.recording)
    a=max(0,row.start-1);b=row.end+1
    x,sr=load_audio(r,a,b,channels=[0]);x=x[:,0]
    z=np.load(QUAL/'test'/row.session/'posterior.npz');p=z['probs'][:,:int(z['count'])]
    times=np.arange(len(p))*.01
    visible=(times>=a)&(times<=b)
    fig,axs=page(3,1,figsize=(6.9,3.9),sharex=True,gridspec_kw={'height_ratios':[.8,1.15,1.3]})
    t=a+np.arange(len(x))/sr
    axs[0].plot(t,x,lw=.35,color=BLUE,rasterized=True);axs[0].set_ylabel('Mic 0')
    freq,clock,spec=stft(x,sr,nperseg=256,noverlap=192)
    db=20*np.log10(abs(spec)+1e-8);axs[1].pcolormesh(clock+a,freq/1000,db,shading='auto',vmin=db.max()-65,vmax=db.max(),cmap='inferno',rasterized=True);axs[1].set_ylabel('kHz')
    rows=[];keys=[]
    for v in s['utterances']:
        if v['end']>a and v['start']<b:
            label=('GT '+str(v['speaker']))
            if label not in keys:keys.append(label)
            low=max(a,v['start']);high=min(b,v['end'])
            axs[2].barh(keys.index(label),high-low,left=low,height=.65,color=ORANGE if v['speaker']==row.ground_truth_speaker else GREY)
            rows.append(dict(kind='GT',speaker=v['speaker'],start=low,end=high))
    for i in range(p.shape[1]):
        on=np.flatnonzero(np.diff(np.pad((visible&(p[:,i]>.25)).astype(int),1)))
        if not len(on):continue
        label=f'Slot {i}';keys.append(label)
        for l,h in on.reshape(-1,2):
            start=max(a,l*.01);end=min(b,h*.01);axs[2].barh(len(keys)-1,end-start,left=start,height=.65,color=BLUE)
            rows.append(dict(kind='slot',speaker=str(i),start=start,end=end))
    axs[2].set(yticks=range(len(keys)),yticklabels=keys,xlabel='Time in meeting (s)',xlim=(a,b));axs[2].tick_params(axis='y',labelsize=6)
    for ax in axs: ax.axvline(row.start,color=ORANGE,lw=.7,ls='--');ax.axvline(row.end,color=ORANGE,lw=.7,ls='--')
    frame=pd.DataFrame(rows).assign(session=row.session,utterance_id=row.utterance_id,target=row.ground_truth_speaker,mapped_slot=row.predicted_speaker,
                                    file=r['audio_paths'][0],audio_sha256=digest(r['audio_paths'][0]),posterior=row.prediction_source,view_start=a,view_end=b)
    save('12_timeline',fig,frame,f'Microphone zero, spectrogram and reference/predicted timelines for {row.session}, target {row.ground_truth_speaker}. Dashed boundaries enclose the missed turn. The selected example is the earliest eligible reappearance after at least 30 s with 1–4 s duration and some overlap, ordered by meeting and start time.')


def matched():
    p=pd.read_csv(OUT/'matched_turns.csv.gz')
    fig,axs=page(2,1,figsize=(7,3.35))
    matrix=[]
    for (ds,d),ax in zip(p.groupby('dataset'),axs):
        m=d[d.before_edits.gt(0)&d.action.ne('raw')].pivot(index='action',columns=['case','utterance_id'],values='recovery_success')
        ax.imshow(m.to_numpy(int),aspect='auto',interpolation='nearest',cmap=ListedColormap(['#edf0f1',BLUE]),vmin=0,vmax=1)
        ax.set(yticks=range(len(m)),yticklabels=[NAMES[k] for k in m.index],title=f'{ds.upper()} · {m.shape[1]} initially inexact turns',xlabel='Reference turn in registered crop order')
        matrix.append(m.T.reset_index().assign(dataset=ds))
    save('06_turn_matrix',fig,pd.concat(matrix),'Dark cells indicate an initially inexact reference turn whose words are all correct after optimal crop-level speaker assignment. A reference turn intersecting a crop is scored on its in-crop words. These lexical events do not establish persistent speaker identity.')
    c=pd.read_csv(OUT/'complementarity.csv').query("cohort=='all'")
    fig,axs=page(1,2,figsize=(7.2,2.9))
    for (ds,d),ax in zip(c.groupby('dataset'),axs):
        x=np.arange(len(d));ax.bar(x,d.gain,color='#c8dce5',label='All recoveries');ax.bar(x,d.unique,color=BLUE,label='Unique to action')
        ax.axhline(d.union.iloc[0],color=ORANGE,ls='--',lw=1,label='Turn oracle union')
        ax.set(xticks=x,xticklabels=[NAMES[k] for k in d.action],title=ds.upper(),ylabel='Recovered turns');ax.tick_params(axis='x',labelrotation=20)
        ax.set_ylim(0,d.union.iloc[0]*1.25)
    axs[0].legend(fontsize=6.6)
    save('07_complementarity',fig,c,'All and exclusive exact lexical recoveries on the same initially inexact turns within each corpus. The dashed union gives a label-informed turn-level selection upper bound. Models receive the input conditions in the evaluation report.')
    g=pd.read_csv(OUT/'channel_budget_replay.csv')
    fig,ax=page(figsize=(4.9,2.7))
    for kind,d,color in [('Optimal varying subset',g[g.policy=='dynamic'],ORANGE),('Best fixed subset',g[g.policy!='dynamic'].groupby('fraction',as_index=False).agg({'budget':'first','gain':'max'}),BLUE)]:
        ax.plot(d.budget/60,d.gain,'o-',ms=4,color=color,label=kind)
    ax.set(xlabel='Measured additional budget (min)',ylabel='Recovered activity misses');ax.grid(alpha=.18);ax.legend(fontsize=7)
    save('09_oracle',fig,g,'Both oracles may choose the recordings using the reference. Only the dynamic oracle may vary the 2-, 4- or 7-microphone subset per recording. Native statistical spatial refinement, 54 LibriCSS recordings, 301 initial activity misses. No lexical scoring in this comparison.')
    c=pd.read_csv(OUT/'compute_policies.csv.gz')
    fig,axs=page(1,2,figsize=(7.25,3.05))
    for (ds,d),ax in zip(c.groupby('dataset'),axs):
        for k,color in [('full array',BLUE),('fixed channel 1',GREY),('quality',GREEN),('confidence','#875781'),('random','#ba8758'),('oracle dynamic',ORANGE)]:
            v=d[d.policy==k].groupby('budget_s').recall.agg(['mean',lambda s:s.quantile(.05),lambda s:s.quantile(.95)]).reset_index()
            ax.plot(v.budget_s,v['mean']*100,marker='.',lw=1.15,color=color,label=k)
            if k=='random':ax.fill_between(v.budget_s,100*v.iloc[:,2],100*v.iloc[:,3],color=color,alpha=.16)
        ax.set(title=ds.upper(),xlabel='Added budget (s)',ylabel='Lexical recovery recall (%)');ax.grid(alpha=.16)
    axs[0].legend(ncol=2,fontsize=6)
    save('10_compute',fig,c.drop(columns='selected'),'At most one extra action per crop from mic 1 or frozen full-array SpatialNet. All policies share the measured budget, candidate actions and baseline recognition. Random band is the 5th–95th percentile over 50 fixed seeds. The signed table reports charged wall time and selected cases.')
    v=pd.read_csv(OUT/'matched_summary.csv').query("cohort=='all' and action!='raw'")
    fig,axs=page(1,2,figsize=(7.35,2.7),sharey=True)
    for (ds,d),ax in zip(v.groupby('dataset'),axs):
        x=np.arange(len(d));ax.bar(x-.18,d.recovered,.36,label='Newly exact',color=BLUE);ax.bar(x+.18,d.damaged,.36,label='Previously exact, lost',color=ORANGE)
        ax.set(xticks=x,xticklabels=[NAMES[k] for k in d.action],title=ds.upper(),ylabel='Reference turns');ax.tick_params(axis='x',labelrotation=20)
    axs[0].legend(fontsize=7)
    save('11_damage',fig,v,'Paired exact-word transitions on all reference turns in the registered two-talker crops. Gains and damage are counts with distinct at-risk denominators, recorded in the source table. Counting changes on one physical array is separate from the historical two-device analysis.')


def extra():
    b=pd.read_csv(OUT/'bearing_sweep.csv').query('source==0')
    fig,ax=page(figsize=(4.9,2.8))
    for _,g in b.groupby('room'):
        ax.plot(g.angle,g.gain,color=GREY,alpha=.55,lw=.8)
    means=b.groupby('angle').gain.mean()
    ax.plot(means.index,means,'o-',color=BLUE,label='Six-room mean')
    ax.set(xticks=means.index,xlabel='Target–interferer azimuth separation (degrees)',ylabel='Target SI-SDR gain (dB)')
    ax.axhline(0,color=DARK,lw=.65);ax.grid(axis='y',alpha=.16);ax.legend(fontsize=7)
    save('05b_angle',fig,b,'Prospectively specified source-zero comparison of frozen PATSE under oracle target direction, equal SIR, and 15 dB SNR. Thin lines join identical room, speech and noise seed with the interferer rotated. Reverberant paths change with source location.')
    f=pd.read_csv(OUT/'all_action_pareto.csv')
    fig,axs=page(1,2,figsize=(7.2,2.7))
    for (ds,sub),ax in zip(f.groupby('dataset'),axs):
        for oracle,g in sub.groupby('oracle'):
            ax.step(g.charged_additional_seconds,100*g.recall,where='post',marker='.',color=ORANGE if oracle else BLUE,
                    label='Label oracle' if oracle else 'Evaluated policies')
        ax.set(title=ds.upper(),xlabel='Actual added time (s, symlog)',ylabel='Recovery recall (%)',xscale='symlog')
        ax.grid(alpha=.18);ax.legend(fontsize=7)
    save('10b_pareto',fig,f.drop(columns='selected'),'Observed non-dominated operating points by actual charged seconds and exact lexical recovery. Four admissible actions, at most one per recording/crop. The MC action pays the complete estimated-enrollment meeting cost. Oracle and executable selection families have separate frontiers. Damage is reported independently; plotted points need not be harm-free.')


if __name__=='__main__':
    F.mkdir(exist_ok=True)
    early(pd.read_csv(OUT/'utterances.csv.gz'))
    matched()
    extra()
