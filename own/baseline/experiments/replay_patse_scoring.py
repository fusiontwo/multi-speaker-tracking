"""Independent original-transcript scoring after frozen LibriReplay target extraction."""
import argparse
import csv
import json
from pathlib import Path
import re

from jiwer import process_words
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.replay_phase_calibration import ROOT,CSV
from experiments.figures import plt,save


def count(ref,hyp):
    score=process_words(' '.join(ref),' '.join(hyp))
    return dict(errors=score.insertions+score.deletions+score.substitutions,insertions=score.insertions,
                deletions=score.deletions,substitutions=score.substitutions,words=len(ref))


def minimum_errors(refs,hyps):
    n=max(len(refs),len(hyps))
    a=list(refs)+[[] for _ in range(n-len(refs))];b=list(hyps)+[[] for _ in range(n-len(hyps))]
    matrix=np.array([[count(r,h)['errors'] for h in b] for r in a])
    ri,hi=linear_sum_assignment(matrix)
    return int(matrix[ri,hi].sum())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--progress',action='store_true',help='Validate and count the completed subset without publishing aggregate performance')
    parser.add_argument('--geometry',action='store_true',help='Score the complete registered physical Eq. 7 profile')
    parser.add_argument('--completed-room-pass',action='store_true',help='Score the development-selected checkpoint from the full local room pass')
    args=parser.parse_args()
    root=Path('results/metrics/patse_replay_geometric/full_streamed') if args.geometry else ROOT
    prefix='replay_geometric' if args.geometry else 'replay_patse'
    if args.completed_room_pass:
        args.geometry=True
        root=Path('results/metrics/patse_full_dialogue_replay')
        prefix='replay_full_room_patse'
    plan=json.loads((ROOT/'protocol.json').read_text())
    frozen=root/'inference_protocol.json'
    corpus={r['path']:r for r in read_jsonl('results/metrics/patse_original_asr/clean_sources.jsonl')}
    inventory=list(csv.DictReader(CSV.open()))
    groups={}
    for row in inventory:
        if row['session_key'] in plan['evaluation']:groups.setdefault(row['recorded_path'],[]).append(row)
    sessions=[];targets=[]
    for file in sorted((root/'recordings').glob('*.json')):
        r=json.loads(file.read_text());key=r['recorded_path'];rows=groups[key]
        if r['protocol_sha256']!=digest(frozen) or r['input_sha256']!=plan['file_map'][key]:
            raise ValueError('Changed transfer output or input')
        refs=[];hyps=[];nword=nerr=0
        for target in rows:
            slot=target['speaker_id'];gt=corpus[target['clean_path']]
            ref=gt['reference'];h=r['asr'][slot];refs.append(ref);hyps.append(h['hypothesis'])
            if r['targets'][slot]['sha256']!=h['input_sha256'] or target['session_key']!=gt['session']:
                raise ValueError('Target or hypothesis mismatch')
            counts=count(ref,h['hypothesis']);nword+=counts['words'];nerr+=counts['errors']
            angles=list(map(int,r['location'].removeprefix('doa_').split('-')))
            gap=abs((angles[0]-angles[1]+180)%360-180)
            bracket=re.search(r'ovlp_(\d+-\d+)',r['session'])[1]
            targets.append(dict(session=r['session'],recording=key,slot=slot,clean_path=target['clean_path'],
                source_speaker=re.search(slot+r'-(\d+)',r['session'])[1],location=r['location'],nominal_gap=gap,
                overlap_bracket=bracket,source_count=len(rows),reference=ref,hypothesis=h['hypothesis'],**counts,
                vad_seconds=h['vad_seconds'],asr_seconds=h['asr_seconds'],model_s=r['targets'][slot]['seconds']))
        sessions.append(dict(session=r['session'],location=r['location'],recording=key,words=nword,errors=nerr,
            cp_errors=minimum_errors(refs,hyps),raw_cp_errors=minimum_errors(refs,[r['asr']['raw']['hypothesis']]),
            duration=r['duration'],source_count=len(rows)))
    if len(sessions)!=len({i['recording'] for i in sessions}):raise ValueError('Duplicated mixture outputs')
    if args.progress:
        print(len(sessions),'recordings verified;',len(targets),'target streams. Full cohort',len(groups));return
    if len(sessions)!=len(groups) or len(targets)!=616 or not (root/'inference_complete.json').is_file():
        raise ValueError('Partial pilot evaluation. Use --progress to audit coverage.')
    t=pd.DataFrame(targets)
    f=pd.DataFrame(sessions)
    write_jsonl(root/'target_scores.jsonl',targets)
    f.to_csv(f'results/tables/{prefix}_recordings.csv',index=False)
    a=t.groupby(['nominal_gap','overlap_bracket'])[['errors','words']].sum().reset_index()
    a['WER']=a.errors/a.words
    a['targets']=t.groupby(['nominal_gap','overlap_bracket']).size().to_numpy()
    a.to_csv(f'results/tables/{prefix}_angle_overlap.csv',index=False)
    grouped=f.groupby('session')[['errors','cp_errors','raw_cp_errors','words']].sum()
    samples=grouped.to_numpy()[np.random.default_rng(2026).integers(0,len(grouped),(2000,len(grouped)))].sum(1)
    summary=dict(recordings=len(f),sessions=len(grouped),target_rows=len(t),unique_clean_targets=t.clean_path.nunique(),
        reference_words=int(f.words.sum()),attributed_errors=int(f.errors.sum()),attributed_WER=f.errors.sum()/f.words.sum(),
        cpWER=f.cp_errors.sum()/f.words.sum(),raw_single_output_cpWER=f.raw_cp_errors.sum()/f.words.sum(),
        session_cluster_ci95={k:np.quantile(samples[:,i]/samples[:,3],[.025,.975]).tolist() for i,k in enumerate(['attributed_WER','cpWER','raw_cpWER'])},
        score_scope='Four recordings per dialogue share source text. Intervals resample dialogues. Speakers may recur within the evaluation partition. The raw stream cpWER penalizes missing speaker streams. Calibration and test speaker IDs are disjoint. A 28-update model uses empirically estimated steering, separate from a physical-coordinate PATSE paper reproduction.',
        code_sha256=digest(__file__),inference_protocol_sha256=digest(frozen))
    if args.geometry:
        summary['score_scope']='Four original physical recordings per dialogue on the registered nine-speaker-disjoint calibration/test protocol. The 28-update pilot uses native Eq. 7 with the PCB layout calibrated on separate speakers. Single-channel cpWER penalizes missing output streams. Confidence intervals resample dialogues. Independent training remains incomplete.'
    if args.completed_room_pass:
        summary['score_scope']='One complete reconstructed 50 h training and 6 h validation room pass. Evaluate the development-selected checkpoint on the same 260 recorded mixtures, 65 dialogues, 616 ordered target streams and original Large-v3 protocol. Confidence intervals resample dialogues.'
    fig,ax=plt.subplots(figsize=(5.85,2.75),layout='constrained')
    for name,color,marker in zip(['0-25','25-50','50-75','75-100'],['#36577b','#308376','#bb7f39','#9b586a'],['o','s','^','D']):
        v=a[a.overlap_bracket==name];ax.plot(v.nominal_gap,v.WER*100,marker=marker,color=color,label=name+'%')
    ax.set_xticks([15,45,90,120]);ax.set_xlabel('Angle between playback slots 0 and 1 (degrees)')
    ax.set_ylabel('Speaker-attributed WER (%)');fig.legend(*ax.get_legend_handles_labels(),title='Dialogue overlap',loc='outside upper center',ncol=4,fontsize=7,frameon=False)
    ax.grid(axis='y',alpha=.2)
    save(fig,prefix+'_target_WER',('Speaker-attributed word error by the angle between playback slots 0 and 1 and the advertised dialogue overlap. All target outputs in a recording share that configuration label. For each recording a locally supervised PATSE pilot uses phase profiles measured on separate calibration speakers and is decoded with fixed Silero VAD and Whisper Large-v3. Four physical recordings share the same source words. This is a diagnostic subset within the public LibriReplay test release.').replace('uses phase profiles measured on separate calibration speakers','uses native geometric phase from an independently fitted microphone-array pose' if args.geometry else 'uses phase profiles measured on separate calibration speakers'),a)
    from experiments.replay_target_angles import analyze
    analyze(root,prefix)
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
