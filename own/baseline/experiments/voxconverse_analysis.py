"""Corpus-level counting and missed-speaker attribution with independent NIST checks."""
import gzip
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from evaluation.intervals import by_speaker, duration, intersect, merge, subtract
from evaluation.io import digest
from experiments.beyond_der_ami_analysis import LABEL, nist_score
from experiments.figures import plt, save


ROOT = Path('results/metrics/beyond_der_voxconverse')
NUMERATORS = ['miss_seconds', 'false_alarm_seconds', 'confusion_seconds']


def classify_speakers(reference, predicted, mapping, uem):
    truths = by_speaker(reference, uem)
    outputs = by_speaker(predicted, uem)
    corresponding = {ref: hyp for hyp, ref in mapping.items()}
    result = []
    for speaker, intervals in truths.items():
        total = duration(intervals)
        if not total:
            continue
        assigned = corresponding.get(speaker)
        correct = outputs.get(assigned, [])
        solo = subtract(intervals, [iv for key, seq in truths.items() if key != speaker for iv in seq])
        covered_solo = duration(intersect(solo, correct))
        wrong = merge(iv for key, seq in outputs.items() if key != assigned for iv in seq)
        absorbed = duration(intersect(subtract(solo, correct), wrong))
        solo_s = duration(solo)
        silence = max(0., solo_s - covered_solo - absorbed)
        recall = duration(intersect(intervals, correct)) / total
        # The authors describe solo-frame outcomes but do not specify a speaker-level
        # tie rule. Retain the seconds, including the small correctly covered portion.
        kind = 'detected'
        if recall < .05:
            if solo_s < 1e-9:
                kind = 'overlap_only'
            elif abs(absorbed - silence) < 1e-9:
                kind = 'tie'
            else:
                kind = 'absorbed' if absorbed > silence else 'silence'
        result.append(dict(speaker=speaker, speaking_s=total, solo_s=solo_s,
                           correct_solo_s=covered_solo, other_only_s=absorbed,
                           silent_solo_s=silence, recall=recall, missed=recall < .05,
                           never_detected=recall == 0., category=kind))
    return result


def read_rttm(data):
    result = []
    for line in data.decode().splitlines():
        if line.strip():
            fields = line.split()
            start, length = map(float, fields[3:5])
            result.append(dict(speaker=fields[7], start=start, end=start+length))
    return result


def collect():
    completion = json.loads((ROOT/'complete.json').read_text())
    protocol = ROOT/'protocol.json'
    if (completion['sessions'], completion['records'], completion['protocol_sha256']) != (232, 696, digest(protocol)):
        raise ValueError('Full original test archive and all predictions are required')
    if completion['archive_MD5'] != json.loads(protocol.read_text())['official_MD5']:
        raise ValueError('Original archive digest mismatch')
    rows, speakers = [], []
    with ZipFile(ROOT/'annotations.zip') as archive, tempfile.TemporaryDirectory() as tmp:
        names = {Path(p).stem:p for p in archive.namelist() if '/test/' in p and p.endswith('.rttm')}
        work = Path(tmp)
        for session, member in sorted(names.items()):
            folder = ROOT/session
            receipt = json.loads((folder/'complete.json').read_text())
            raw_ref = archive.read(member)
            reference = read_rttm(raw_ref)
            ref = work/'ref.rttm'
            ref.write_bytes(raw_ref)
            if receipt['protocol_sha256'] != digest(protocol) or {i['profile'] for i in receipt['outputs']} != set(LABEL):
                raise ValueError('Different recording protocol or model set')
            for item in receipt['outputs']:
                profile = item['profile']
                path = folder/(profile+'.json')
                per_turn = folder/(profile+'_turns.jsonl.gz')
                if digest(path) != item['prediction_metric_sha256'] or digest(per_turn) != item['turns_sha256']:
                    raise ValueError(f'Changed output in {folder}')
                pred = json.loads(path.read_text())
                m = pred['metric']
                with gzip.open(per_turn,'rt') as f:
                    if sum(1 for line in f if line.strip()) != len(reference):
                        raise ValueError('Incomplete per-turn rows')
                uem = work/'scored.uem'
                uem.write_text(f"{session} 1 0 {m['audio_s']:.9f}\n")
                independent = nist_score(session,pred,ref,uem,work)
                discrepancy = max(abs(v-m[k]) for k,v in independent.items())
                if discrepancy > .005001:
                    raise ValueError(f'Independent DER score discrepancy in {session} {profile}: {discrepancy}')
                count_error = m['first_stop'] - m['reference_count']
                rows.append({**{k:v for k,v in m.items() if k not in ('mapping','scored_uem')},
                             'count_bias':count_error,'count_hit':count_error == 0,
                             'count_within_one':abs(count_error) <= 1, 'nist_max_abs_s':discrepancy})
                for row in classify_speakers(reference,pred['segments'],m['mapping'],m['scored_uem']):
                    speakers.append(dict(session=session,profile=profile,
                                         reference_count=m['reference_count'],**row))
    return pd.DataFrame(rows),pd.DataFrame(speakers)


def summarize(frame):
    summary = []
    for group, selected in [('all',frame),('1–8',frame[frame.reference_count <= 8]),
                            ('5–8',frame[frame.reference_count.between(5,8)]),
                            ('9+',frame[frame.reference_count > 8])]:
        for profile, t in selected.groupby('profile'):
            values = t[NUMERATORS+['reference_speaker_seconds']].to_numpy()
            totals = values.sum(axis=0)
            draws = np.random.default_rng(2026).integers(0,len(t),(2000,len(t)))
            simulated = values[draws].sum(axis=1)
            ci = np.quantile(simulated[:,:3].sum(1)/simulated[:,3],[.025,.975])
            errors = t.count_bias.to_numpy()
            count_ci = np.quantile((errors[draws] == 0).mean(1),[.025,.975])
            summary.append(dict(group=group,profile=profile,recordings=len(t),
                speakers=int(t.reference_count.sum()),turns=int(t.turns.sum()),turn_misses=int(t.miss_turns.sum()),
                DER=float(totals[:3].sum()/totals[3]),MI=totals[0]/totals[3],FA=totals[1]/totals[3],
                CF=totals[2]/totals[3],DER_ci_low=ci[0],DER_ci_high=ci[1],
                JER=float(np.average(t.JER,weights=t.reference_count)),count_exact=int(t.count_hit.sum()),
                exact=float(t.count_hit.mean()),exact_ci_low=count_ci[0],exact_ci_high=count_ci[1],
                within_one=float(t.count_within_one.mean()),bias=float(errors.mean()),
                MAE=float(abs(errors).mean()),RTF=float((t.model_s+t.feature_s).sum()/t.audio_s.sum())))
    return pd.DataFrame(summary)


def main():
    frame, speakers = collect()
    if len(frame) != 696 or frame.duplicated(['session','profile']).any():
        raise ValueError('Incomplete cohort')
    stats = summarize(frame)
    frame.to_csv('results/tables/voxconverse_session_scores.csv',index=False)
    speakers.to_csv('results/failure_analysis/voxconverse_speakers.csv',index=False)
    crowded = speakers[speakers.reference_count.between(5,8)]
    missed = crowded.groupby(['profile','category']).size().unstack(fill_value=0)
    missed.to_csv('results/tables/voxconverse_crowded_speaker_errors.csv')
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.75),layout='constrained')
    colors = ['#335877','#239085','#ac6835']
    counts = sorted(frame.reference_count.unique())
    portable = []
    for (profile,label),color in zip(LABEL.items(),colors):
        subsets = frame[frame.profile == profile].groupby('reference_count')
        for n,t in subsets:
            portable.append(dict(profile=profile,n_ref=n,recordings=len(t),
                                 mean_first_stop=t.first_stop.mean(),exact=t.count_hit.mean()))
        pts = pd.DataFrame(portable).query('profile == @profile')
        axes[0].plot(pts.n_ref,pts.mean_first_stop,marker='.',color=color,label=label,lw=1.2)
        axes[1].plot(pts.n_ref,100*pts.exact,marker='.',color=color,lw=1.2)
    axes[0].plot([1,8],[1,8],'--',color='0.6',label='Exact count',lw=.8)
    for ax in axes:
        ax.set_xlabel('Reference speakers per recording')
        ax.grid(axis='y',alpha=.2)
        ax.set_xlim(min(counts)-.25,max(counts)+.25)
    axes[0].set_ylabel('Mean first-stop estimate')
    axes[1].set_ylabel('Exact-count accuracy (%)')
    axes[0].legend(fontsize=7,frameon=False)
    save(fig,'voxconverse_count_by_roster','First-stop speaker counting on the complete VoxConverse v0.3 test archive. The three EEND-TA checkpoints were trained on local meeting data and frozen before transfer. Counts above eight exceed the configured output capacity. Points are file-weighted means within each observed reference count; underlying recording counts are included in the accompanying table.',pd.DataFrame(portable))
    out = dict(protocol_sha256=digest(ROOT/'protocol.json'),completion_sha256=digest(ROOT/'complete.json'),
               scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),analysis_sha256=digest(__file__),
               max_nist_difference_seconds=float(frame.nist_max_abs_s.max()),conditions=stats.to_dict('records'),
               crowded_speaker_counts=missed.to_dict('index'),sessions=232,conditions_scored=len(frame),
               scope='Local EEND-TA transfer. Official v0.3 test RTTM and waveform-duration UEM. Bootstrap resamples recordings, without source-show clusters. Missed-speaker attribution uses a declared dominant solo-duration rule with explicit ties and 5% recall, separately retaining exact-zero recall.')
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(stats.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
