"""Measured exploratory localization transfer; no ASR/recovery-policy claims."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.phasecoder_transfer import score
from experiments.figures import plt, save

ROOT = Path('results/metrics/phasecoder_locata_transfer')
PROFILES = ['shared_gain8', 'shared_gain4', 'shared_gain2', 'shared_gain_zero_MPE8']
LABELS = ['8 ch', '4 ch', '2 ch (OOD)', '8 ch, no MPE']
COLORS = ['#0072B2', '#009E73', '#D55E00', '#CC79A7']


def estimate(frame, field, denominator=None):
    # Keep zero-denominator recordings in the resampling population. Conditional
    # MAE excludes abstaining frames from sums, not their recording clusters.
    pairs = []
    for _, g in frame.groupby('recording'):
        valid = g[field].notna()
        pairs.append([float(g.loc[valid, field].sum()),
            float(g.loc[valid, denominator].sum()) if denominator else float(valid.sum())])
    if not pairs or not np.sum(pairs, axis=0)[1]:
        return dict(mean=None, low=None, high=None, denominator=0, recordings=len(pairs))
    pairs = np.asarray(pairs, float)
    rng = np.random.default_rng(2026)
    draws = pairs[rng.integers(len(pairs), size=(2000, len(pairs)))].sum(1)
    values = draws[draws[:, 1] > 0, 0] / draws[draws[:, 1] > 0, 1]
    lo, hi = np.quantile(values, [.025, .975]) if len(pairs) > 1 else (None, None)
    return dict(mean=float(pairs[:, 0].sum()/pairs[:, 1].sum()),
        low=None if lo is None else float(lo), high=None if hi is None else float(hi),
        denominator=int(pairs[:, 1].sum()), recordings=len(pairs))


def main():
    configs = [json.loads((ROOT/s/'protocol_lock.json').read_text()) for s in ['dev', 'eval']]
    assert configs[0]['config_sha256'] == configs[1]['config_sha256']
    output = ROOT/'analysis'; output.mkdir(exist_ok=True)
    rows = []
    for split in ['dev', 'eval']:
        for profile in PROFILES:
            for path in sorted((ROOT/split/profile).glob('task*.jsonl')):
                records = read_jsonl(path)
                for record in records:
                    rows.extend(score(record, majority, True) for majority in [True, False])
        for path in sorted((Path('results/metrics/phasecoder_locata')/split).glob('task*.jsonl')):
            for record in read_jsonl(path):
                for signed in [False, True]:
                    row = dict(record, profile='original_gain_signed' if signed else 'original_gain_unsigned')
                    rows.extend(score(row, majority, signed) for majority in [True, False])
    # Keep both previously declared distance interpretations; do not select the
    # one with lower observed error. No physical elevation bounds are invented.
    for row in rows:
        active=[s for s in row['sources'] if (s['activity_fraction']>=.5 if row['vad_profile']=='majority' else s['activity_fraction']>0)]
        k=row['distance_bin']
        row['distance_abstention']=k==12
        for name,count in [('readme_eq11',12),('official_colab',13)]:
            value=None if k==12 else float(np.linspace(.1,6.,count)[k])
            row[name+'_distance_prediction_m']=value
            row[name+'_distance_error_m']=abs(value-active[0]['distance_m']) if value is not None and len(active)==1 else None
    write_jsonl(output/'frame_scores.jsonl', rows)
    df = pd.DataFrame(rows); summaries = []
    for (split, profile, vad), group in df.groupby(['split', 'profile', 'vad_profile']):
        for scope, g in [('all_speech', group[group.active_source_count > 0]),
                         ('single_source', group[group.active_source_count == 1]),
                         ('multiple_sources', group[group.active_source_count > 1])]:
            silence = group[group.active_source_count == 0]
            summaries.append(dict(split=split, profile=profile, vad=vad, scope=scope,
                frames=len(g), source_instances=int(g.active_source_count.sum()),
                correct=int(g.correct_at_10.sum()), abstentions=int(g.abstention.sum()),
                accuracy=estimate(g, 'correct_at_10'),
                source_recall=estimate(g, 'source_true_positives', 'active_source_count'),
                conditional_MAE=estimate(g, 'nearest_error_degrees'),
                distance_abstentions=int(g.distance_abstention.sum()),
                readme_distance_MAE=estimate(g, 'readme_eq11_distance_error_m'),
                colab_distance_MAE=estimate(g, 'official_colab_distance_error_m'),
                abstention180_MAE=estimate(g, 'penalized_error_degrees'),
                equal_recording_accuracy=None if not len(g) else float(g.groupby('recording').correct_at_10.mean().mean()),
                silence_frames=len(silence), silence_false_detections=int(silence.false_detection_on_silence.sum()),
                silence_false_rate=estimate(silence, 'false_detection_on_silence')))
    primary = df[(df.vad_profile == 'majority') & (df.active_source_count > 0)]
    complement = []; paired = []; conditions = []
    for split, split_rows in primary[primary.profile.isin(PROFILES)].groupby('split'):
        matrix = split_rows.pivot(index=['recording', 'frame'], columns='profile', values='correct_at_10')[PROFILES]
        assert not matrix.isna().any().any()
        matrix.to_csv(output/f'{split}_success_matrix.csv')
        union = matrix.any(axis=1); fixed = matrix.sum().idxmax()
        gap_frame = matrix.reset_index()[['recording', 'frame']].copy()
        gap_frame['gap'] = union.astype(int).to_numpy() - matrix[fixed].astype(int).to_numpy()
        best8 = matrix['shared_gain8']
        for profile in PROFILES:
            success = matrix[profile]
            unique = success & ~matrix.drop(columns=profile).any(axis=1)
            complement.append(dict(split=split, profile=profile, frames=len(matrix),
                correct=int(success.sum()), unique_correct=int(unique.sum()),
                gain_vs_gain8=int((success & ~best8).sum()),
                damage_vs_gain8=int((~success & best8).sum()),
                oracle_union_correct=int(union.sum()), best_fixed_profile=fixed,
                best_fixed_correct=int(matrix[fixed].sum()),
                oracle_gap=int(union.sum()-matrix[fixed].sum()),
                oracle_gap_fraction_CI=estimate(gap_frame, 'gap')))
            delta = gap_frame[['recording', 'frame']].copy()
            delta['difference'] = success.astype(int).to_numpy()-best8.astype(int).to_numpy()
            paired.append(dict(split=split, profile=profile, difference=estimate(delta, 'difference')))
        for profile, g in split_rows.groupby('profile'):
            for lo, hi in [(0, 15), (15, 30), (30, 60), (60, 120), (120, 180)]:
                subset = g[(g.active_source_count > 1) & (g.minimum_active_angular_separation >= lo) &
                           ((g.minimum_active_angular_separation <= hi) if hi == 180 else (g.minimum_active_angular_separation < hi))]
                if len(subset):
                    conditions.append(dict(split=split, profile=profile, angle_low=lo, angle_high=hi,
                        frames=len(subset), accuracy=estimate(subset, 'correct_at_10'),
                        source_recall=estimate(subset, 'source_true_positives', 'active_source_count')))
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in complement]).to_csv(output/'complementarity.csv', index=False)
    result = dict(status='completed_exploratory_transfer_with_measured_channel_MPE_comparison',
        exact_paper_reproduction=False, pristine_holdout=False,
        config_sha256=configs[0]['config_sha256'], analysis_sha256=digest(__file__),
        summaries=summaries, complementarity=complement, paired_differences=paired, angular_conditions=conditions,
        inference_profiles=4, unique_recordings=31, frames_per_profile=771,
        total_new_frame_predictions=3084,
        limits=['Prior unsigned eval outputs were inspected; settings fixed before this transfer only.',
            'Signed decoder and common gain are unverified author-training conventions.',
            'Nearest-source association is an oracle; at most one source matched per frame.',
            'Direction correctness is not recovered speech, identity, transcription or an implemented selector.',
            'Channel/MPE ablations alter inference only; two microphones are outside the trained range.',
            'Subset targets use their measured subset centroids; common gain uses full8 input and its IO cost.',
            'Clustering by recording does not guarantee independent speakers/rooms across LOCATA records.',
            'Common gain uses the whole retained recording; no streaming-latency claim.'])
    (output/'summary.json').write_text(json.dumps(result, indent=2))
    base_caption = ('Exploratory LOCATA contract transfer using the unchanged published PhaseCoder checkpoint; '
        'common recording gain and an unverified signed azimuth decoder were motivated by development results. '
        'Earlier unsigned evaluation outputs had already been inspected, so this is not a pristine holdout or exact paper reproduction. '
        'Official majority array VAD selects scoring only. Abstentions count as incorrect. Error bars are 95% recording-cluster bootstrap intervals (2,000 draws). ')
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.9)); table=[]
    profiles = ['original_gain_unsigned','original_gain_signed','shared_gain8']
    labels = ['Original gain\nunsigned grid','Original gain\nsigned grid','Common gain\nsigned grid']
    for ax, split in zip(axes,['dev','eval']):
        for i, profile in enumerate(profiles):
            s = next(s for s in summaries if (s['split'],s['profile'],s['vad'],s['scope'])==(split,profile,'majority','all_speech'))
            value=s['accuracy']; c=['#7D8790','#D55E00','#0072B2'][i]
            ax.bar(i,100*value['mean'],color=c,width=.65,edgecolor='white')
            ax.errorbar(i,100*value['mean'],yerr=[[100*(value['mean']-value['low'])],[100*(value['high']-value['mean'])]],fmt='none',color='#263238',capsize=3)
            ax.text(i,100*value['high']+3,f"{s['correct']}/{s['frames']}",ha='center',fontsize=8)
            table.append(dict(split=split,profile=profile,correct=s['correct'],abstentions=s['abstentions'],**value))
        ax.set(title=f'{split.capitalize()} · {s["frames"]} speech frames',xticks=range(3),xticklabels=labels,ylim=(0,108),xlabel='Input / decoder profile');ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Nearest-source Acc@10° (%)');fig.tight_layout()
    save(fig,'phasecoder_contract_transfer',base_caption+'Counts above bars are correct / scored speech frames. No-source outputs are retained as errors.',pd.DataFrame(table))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9)); table=[]
    for ax,metric,label in zip(axes,['accuracy','source_recall'],['Nearest-source Acc@10° (%)','Active-source recall@10° (%)']):
        for j,scope in enumerate(['single_source','multiple_sources']):
            for i,(profile,color) in enumerate(zip(PROFILES,COLORS)):
                s=next(s for s in summaries if (s['split'],s['profile'],s['vad'],s['scope'])==('eval',profile,'majority',scope))
                v=s[metric]; x=j+(i-1.5)*.16
                ax.errorbar(x,100*v['mean'],yerr=[[100*(v['mean']-v['low'])],[100*(v['high']-v['mean'])]],fmt=['o','s','^','D'][i],color=color,capsize=2,label=LABELS[i] if j==0 else None)
                table.append(dict(scope=scope,metric=metric,profile=profile,frames=s['frames'],**v))
        ax.set(xticks=[0,1],xticklabels=['One active source','Multiple active sources'],ylim=(0,105),xlabel='Official array VAD',ylabel=label);ax.grid(axis='y',alpha=.18)
    axes[0].legend(frameon=False,fontsize=7,loc='lower left');fig.tight_layout()
    save(fig,'phasecoder_transfer_channel_coverage',base_caption+'Evaluation split, fixed first-channel subsets and zero-MPE ablation. Two channels are outside the trained 3–8 range. At most one active source can match the single direction head. Zero MPE retains all multichannel phase/magnitude input.',pd.DataFrame(table))
    matrix=pd.read_csv(output/'eval_success_matrix.csv').set_index(['recording','frame'])[PROFILES]
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.4),gridspec_kw={'width_ratios':[1.25,1]})
    axes[0].pcolormesh(np.arange(5)-.5,np.arange(len(matrix)+1)-.5,matrix.to_numpy(int),
        cmap=ListedColormap(['#EDF0F2','#0072B2']),vmin=0,vmax=1,rasterized=False)
    axes[0].set_ylim(len(matrix)-.5,-.5)
    axes[0].set(xticks=range(4),xticklabels=['8','4','2*','8 / no MPE'],xlabel='Microphones / geometry profile',ylabel='Speech frame (fixed recording/time order)',title=f'All {len(matrix)} evaluation speech frames')
    changes=np.where(matrix.index.get_level_values('recording')[1:]!=matrix.index.get_level_values('recording')[:-1])[0]+.5
    for y in changes:axes[0].axhline(y,color='white',lw=.4)
    axes[0].legend(handles=[Patch(color='#0072B2',label='Correct'),Patch(color='#EDF0F2',label='Incorrect / abstain')],loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,fontsize=7)
    cs=[c for c in complement if c['split']=='eval']; ys=np.arange(4)
    axes[1].barh(ys,[c['correct'] for c in cs],color=COLORS,alpha=.7,label='Total correct')
    axes[1].barh(ys,[c['unique_correct'] for c in cs],color=COLORS,edgecolor='#263238',hatch='//',label='Unique correct')
    for y,c in zip(ys,cs):axes[1].text(c['correct']+3,y,f"{c['correct']} ({c['unique_correct']} unique)",va='center',fontsize=7)
    axes[1].axvline(cs[0]['oracle_union_correct'],color='#263238',ls='--',lw=1,label='GT oracle union')
    axes[1].set(yticks=ys,yticklabels=LABELS,xlabel='Correctly localized frames',xlim=(0,len(matrix)*1.13),title='Profile complementarity');axes[1].invert_yaxis();axes[1].legend(loc='lower right',frameon=False,fontsize=7)
    fig.tight_layout()
    save(fig,'phasecoder_transfer_complementarity',base_caption+'All speech frames appear in fixed recording/time order. Parentheses count successes unique to one profile. The GT-aware union chooses a profile after seeing the reference; it is an analysis upper bound for at least one localized direction, not speech recovery or an inference policy. *Two microphones are outside the trained range.',pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in cs]))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8)); table=[]
    for i,(profile,color) in enumerate(zip(PROFILES,COLORS)):
        s=next(s for s in summaries if (s['split'],s['profile'],s['vad'],s['scope'])==('eval',profile,'majority','all_speech'))
        c=next(c for c in cs if c['profile']==profile);v=s['silence_false_rate']
        axes[0].bar(i,100*v['mean'],color=color,width=.64)
        axes[0].errorbar(i,100*v['mean'],yerr=[[100*(v['mean']-v['low'])],[100*(v['high']-v['mean'])]],fmt='none',color='#263238',capsize=3)
        axes[1].scatter(c['damage_vs_gain8'],c['gain_vs_gain8'],color=color,marker=['o','s','^','D'][i],s=45,label=LABELS[i])
        table.append(dict(profile=profile,gained=c['gain_vs_gain8'],lost=c['damage_vs_gain8'],silence_frames=s['silence_frames'],false_detections=s['silence_false_detections'],**v))
    axes[0].set(xticks=range(4),xticklabels=['8 ch','4 ch','2 ch*','No MPE'],ylabel='Direction outputs in silence (%)',xlabel='Common-gain profile',ylim=(0,105));axes[0].grid(axis='y',alpha=.18)
    axes[1].set(xlabel='Previously correct directions lost (frames)',ylabel='Newly correct directions (frames)');axes[1].legend(frameon=False,fontsize=7);axes[1].grid(alpha=.18);fig.tight_layout()
    save(fig,'phasecoder_transfer_false_and_damage',base_caption+'Left: non-abstaining direction outputs when no source reaches 50% VAD occupancy; these frames can contain brief speech, so this is not proof of acoustic hallucination. Right: gain/loss relative to common-gain eight-channel inference on speech frames. No audio, words or speaker identities are recovered here.',pd.DataFrame(table))
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.15));table=[]
    bins=[(0,15),(15,30),(30,60),(60,120),(120,180)]
    counts={}
    for profile,color,marker,label in [('shared_gain8','#0072B2','o','8 ch'),('shared_gain4','#009E73','s','4 ch')]:
        for metric,ax in zip(['accuracy','source_recall'],axes):
            points=[]
            for i,(lo,hi) in enumerate(bins):
                matches=[c for c in conditions if (c['split'],c['profile'],c['angle_low'],c['angle_high'])==('eval',profile,lo,hi)]
                if not matches:continue
                c=matches[0];v=c[metric];x=i+(-.04 if profile=='shared_gain8' else .04)
                ax.errorbar(x,100*v['mean'],yerr=[[100*(v['mean']-v['low'])],[100*(v['high']-v['mean'])]],fmt=marker,color=color,capsize=3)
                points.append((x,100*v['mean']));table.append(dict(profile=profile,metric=metric,angle_low=lo,angle_high=hi,frames=c['frames'],**v))
                if profile=='shared_gain8':counts[i]=(c['frames'],v['recordings'])
            ax.plot(*np.asarray(points).T,color=color,lw=1,label=label)
    for ax,label in zip(axes,['Nearest-source Acc@10° (%)','Active-source recall@10° (%)']):
        ticklabels=[f'{lo}–{hi}\nn={counts.get(i,(0,0))[0]}\nk={counts.get(i,(0,0))[1]}' for i,(lo,hi) in enumerate(bins)]
        ax.set(xticks=range(5),xticklabels=ticklabels,ylim=(0,105),ylabel=label,xlabel='Minimum active-source separation (°)');ax.grid(axis='y',alpha=.18)
    axes[0].legend(frameon=False,loc='lower left');fig.tight_layout()
    save(fig,'phasecoder_transfer_angular_separation',base_caption+'Evaluation frames with multiple active sources only. Azimuth bins are left-inclusive/right-exclusive, except the final bin includes180°. n is speech-frame count and k is recording count for the eight-channel profile; subset-centroid bins are saved separately. The measured-geometry four- and eight-channel profiles are displayed. Empty bins have no fabricated point. The observed bins do not establish monotonic collapse or a causal angular-separation effect: source count, room and geometry differ, and the smallest-angle bin has just two recordings. This measures direction estimation, not speech recovery.',pd.DataFrame(table))
    print(json.dumps(dict(new_predictions=3084,complementarity=cs,summaries=[s for s in summaries if s['vad']=='majority' and s['scope']=='all_speech']),indent=2))


if __name__=='__main__':
    main()
