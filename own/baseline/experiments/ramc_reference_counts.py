"""Score identical RAMC predictions on author RTTM tracks and on identified participants."""
import argparse
import csv
import gzip
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.figures import plt, save as save_figure
from experiments.ramc_analysis import rttm_turns
from scripts.serial_experiments import save

ROOT = Path('results/metrics/ramc_reference_counts')
TA = Path('results/metrics/beyond_der_ramc_repack')
EDA = Path('results/metrics/ramc_eda')
IDENTITY = Path('results/metrics/ramc_official_member_identity/complete.json')
UNATTRIBUTED = 'G00000000'
KINDS = ['all annotation tracks', 'identified participants']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('profiles', choices=['ta', 'eda'])
    selection = parser.parse_args().profiles
    dst = ROOT / selection
    dst.mkdir(parents=True, exist_ok=True)
    source = json.loads(IDENTITY.read_text())
    receipt = json.loads((TA/'complete.json').read_text())
    inputs = {str(p):digest(p) for p in [IDENTITY, TA/'complete.json', TA/'summary.json']}
    if selection == 'eda':
        eda = json.loads((EDA/'complete.json').read_text())
        inputs[str(EDA/'complete.json')] = digest(EDA/'complete.json')
    else:
        canonical = pd.read_csv('results/tables/ramc_repack_session_scores.csv').set_index(['session','profile'])
    rows = []
    event_types = Counter()
    role_rows = []
    ledger = dst/'participant_turns.jsonl.gz'
    with tempfile.TemporaryDirectory() as tmp, gzip.open(ledger,'wt', encoding='utf8') as turns_file:
        work = Path(tmp)
        for sid, audio_hash in sorted(source['original_audio_sha256'].items()):
            base = TA/sid
            annotations = base/'reference.txt'
            if digest(annotations) != source['original_transcript_sha256'][sid] or digest(base/'predictions.json') != receipt['receipts'][sid]['predictions.json']:
                raise ValueError('Source transcript or saved prediction changed')
            parent = json.loads((base/'predictions.json').read_text())
            if parent['audio_sha256'] != audio_hash:
                raise ValueError('Audio provenance mismatch')
            preds = parent['profiles']
            if selection == 'eda':
                fp = EDA/(sid+'.json')
                if digest(fp) != eda['receipts'][sid]:
                    raise ValueError('EDA output changed')
                output = json.loads(fp.read_text())
                if output['audio_sha256'] != audio_hash or output['frames'] != parent['frames']:
                    raise ValueError('Different EDA waveform')
                preds = {'eda_baseline':output}
            all_turns = rttm_turns(annotations)
            participant_turns = [u for u in all_turns if u['speaker'] != UNATTRIBUTED]
            events = [u for u in all_turns if u['speaker'] == UNATTRIBUTED]
            event_types.update(u['text'].strip() for u in events)
            metadata = [l.split('\t',4) for l in annotations.read_text(encoding='utf-8-sig').splitlines()]
            if any(u[2].split(',')[0] != '无' for u in metadata if u[1] == UNATTRIBUTED):
                raise ValueError('Ambiguous identity for an unattributed event')
            duration = parent['frames']/parent['sample_rate']
            role_rows.append(dict(session=sid, participant_ids=len({u['speaker'] for u in participant_turns}),
                                  participant_rows=len(participant_turns),event_rows=len(events),
                                  publisher_ids=len({u['speaker'] for u in all_turns})))
            uem = [[0.,duration]]
            upath = work/'input.uem'
            upath.write_text(f'{sid} 1 0 {duration:.9f}\n')
            for kind, truth in zip(KINDS, [all_turns,participant_turns], strict=True):
                ref = work/'ref.rttm'
                ref.write_text(''.join(f"SPEAKER {sid} 1 {u['start']:.9f} {u['duration']:.2f} <NA> <NA> {u['speaker']} <NA> <NA>\n" for u in truth if u['duration']>0))
                session = dict(dataset='MagicData-RAMC',session=sid,split='test',leakage_group=sid,uem=uem,utterances=truth)
                for profile, pred in preds.items():
                    metric = diarization(truth,pred['segments'],uem)
                    native = nist_score(sid,pred,ref,upath,work)
                    if max(abs(metric[k]-v) for k,v in native.items()) > .005001:
                        raise ValueError('Native NIST disagreement')
                    if selection=='ta' and kind==KINDS[0] and abs(metric['DER']-canonical.loc[(sid,profile),'DER'])>1e-8:
                        raise ValueError('Author RTTM control differs')
                    count = pred['first_stop']
                    rows.append(dict(session=sid,reference=kind,profile=profile,reference_count=metric['reference_count'],
                                first_stop=count,absolute_count_error=abs(count-metric['reference_count']),
                                exact_count=(count==metric['reference_count']),DER=metric['DER'],JER=metric['JER'],**native))
                    if kind==KINDS[1]:
                        for row in attach_prediction(session,'official_wav',profile,pred['segments'],metric):
                            turns_file.write(json.dumps(row,ensure_ascii=False)+'\n')
    table = pd.DataFrame(rows)
    roles = pd.DataFrame(role_rows)
    if len(roles)!=43 or set(roles.participant_ids)!={2} or not roles.publisher_ids.eq(3).all():
        raise ValueError('Unexpected reference-role inventory')
    files = {str(ledger.name):digest(ledger)}
    for frame, name in [(table,'scores.csv'),(roles,'reference_roles.csv')]:
        path = dst/name
        frame.to_csv(path,index=False)
        files[name] = digest(path)
    records = []
    rng = np.random.default_rng(2026)
    samples = rng.integers(0,len(roles),size=(2000,len(roles)))
    for (profile, reference), group in table.groupby(['profile','reference']):
        g=group.sort_values('session')
        errors=g[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum(axis=1).to_numpy()
        den=g.reference_speaker_seconds.to_numpy()
        ms=g.absolute_count_error.to_numpy()
        ci=np.quantile(ms[samples].mean(axis=1),[.025,.975]).tolist()
        records.append(dict(profile=profile,reference=reference,meetings=len(g),pooled_DER=errors.sum()/den.sum(),
                    pooled_DER_CI95=np.quantile(errors[samples].sum(axis=1)/den[samples].sum(axis=1),[.025,.975]).tolist(),
                    count_MAE=ms.mean(),count_MAE_CI95=ci,exact_count=int(g.exact_count.sum())))
    tag='ramc_reference_count_'+selection
    drawing=pd.DataFrame(records)
    fig,ax=plt.subplots(figsize=(4.8,2.6),layout='constrained')
    names={'baseline':'TA baseline','hybrid_alpha1':'TA hybrid α=1','hybrid_alpha2':'TA hybrid α=2','eda_baseline':'EDA baseline'}
    labels=list(sorted(table.profile.unique()))
    for offset,kind,color,marker in zip([-.12,.12],KINDS,['#496981','#b85d3e'],['o','s'],strict=True):
        group=drawing[drawing.reference.eq(kind)].set_index('profile').loc[labels]
        values=group.count_MAE.to_numpy()
        ci=np.stack(group.count_MAE_CI95)
        ax.errorbar(values,np.arange(len(labels))+offset,xerr=np.array([values-ci[:,0],ci[:,1]-values]),label=kind.capitalize(),fmt=marker,color=color,capsize=3,ms=4)
    ax.set_yticks(np.arange(len(labels)),[names[n] for n in labels]);ax.invert_yaxis()
    ax.set_xlabel('Mean absolute speaker count error (speakers)');ax.grid(axis='x',alpha=.18);ax.set_xlim(left=0)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=2,fontsize=8,frameon=False)
    save_figure(fig,tag,'Speaker-count error on the same frozen model outputs for 43 MagicData-RAMC test dialogues. The author conversion retains each event row in the RTTM. Each dialogue has two identified participants and one shared label for unattributed events. Removing that label changes the reference inventory. Error bars show 95% recording-bootstrap intervals. Full-waveform DER under each reference is available in the source scores.',drawing)
    save(dst/'summary.json',dict(conversations=len(roles),participant_turns=int(roles.participant_rows.sum()),unattributed_events=int(roles.event_rows.sum()),
         labels_per_conversation=3,identified_participants=2,event_text_counts=dict(event_types),conditions=records,figure=tag,files=files,
         inputs=inputs,code_sha256=digest(__file__),scope='Post-hoc label semantics audit on identical frozen outputs. Full author conversion retained as a control. '
         'Participant scoring removes only G00000000 rows from the reference, leaves their times in the UEM, and includes all rows assigned to an identified speaker. No threshold selection.'))


if __name__=='__main__':
    main()
