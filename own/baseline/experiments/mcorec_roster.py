"""Compare audio-only first-stop predictions with the publisher's target participant roster."""
import json
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest, load_audio, read_jsonl, write_jsonl
from evaluation.intervals import by_speaker
from experiments.figures import plt,save

OUT=Path('results/metrics/mcorec_roster')
PROFILES=['baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline']


def main():
    OUT.mkdir(exist_ok=True);(OUT/'predictions').mkdir(exist_ok=True)
    mf=Path('results/manifests/sessions.jsonl')
    sessions=[s for s in read_jsonl(mf) if s['dataset']=='mcorec']
    roster=[]
    for s in sessions:
        rec=s['recordings'][0]; folder=Path(rec['audio_paths'][0]).parent
        meta=folder/'metadata.json';source=json.loads(meta.read_text())
        ids=set(source)
        directories={p.name for p in (folder/'speakers').glob('spk_*') if p.is_dir()}
        if ids!=directories or not all(i.startswith('spk_') and 'central' in source[i] for i in ids):
            raise ValueError('Target metadata and participant directories differ')
        annotated={u['speaker'] for u in s['utterances']}
        in_uem=set(by_speaker(s['utterances'],s['uem']))
        roster.append(dict(session=s['session'],split=s['split'],target_participants=len(ids),
            metadata_sha256=digest(meta),utterance_speaker_count=len(annotated) if annotated else None,
            active_in_UEM=len(in_uem) if annotated else None,identity_agreement=(annotated==ids) if annotated else None,
            active_UEM_identity_agreement=(ids==in_uem) if annotated else None))
    write_jsonl(OUT/'target_rosters.jsonl',roster)
    truth={r['session']:r for r in roster if r['split']=='test'}
    if len(truth)!=67 or len(sessions)!=148:raise ValueError('Unexpected publisher roster coverage')
    checkpoints={k:Path('checkpoints')/('beyond_der_local_'+k)/'averaged.pt' for k in PROFILES}
    conditions=dict(manifest=digest(mf),roster_sha256=digest(OUT/'target_rosters.jsonl'),seed=2026,
        models={k:digest(v) for k,v in checkpoints.items()},script=digest(__file__),device='cpu',torch_version=str(torch.__version__),
        setup='Full native mono PCM, same 0.5 activity/first-stop thresholds and session-derived EDA generator as the local evaluation. Each checkpoint processed all 67 held-out sessions. The roster is used only after blind inference. No speaker-time reference is available on test. No visual or metadata inputs enter a model.')
    protocol=OUT/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text())!=conditions:raise ValueError('Changed frozen evaluation protocol')
    protocol.write_text(json.dumps(conditions,indent=2)+'\n')
    torch.manual_seed(2026);torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    models={k:load_checkpoint(v,'cpu') for k,v in checkpoints.items()}
    for k,(_,_,ck) in models.items():
        groups={g for group in ['train_groups','dev_groups'] for g in ck['training_provenance'][group]}
        if len(ck['averaging'])!=10 or any(s['leakage_group'] in groups for s in sessions if s['split']=='test'):
            raise ValueError('Held-out group contamination or model averaging mismatch')
    rows=[]
    for s in sessions:
        if s['split']!='test':continue
        target=s['session'];saved=OUT/'predictions'/(target+'.json')
        if not saved.is_file():
            rec=s['recordings'][0]; audio=Path(rec['audio_paths'][0])
            start=perf_counter();wave,rate=load_audio(rec);x=features(wave,rate,models['baseline'][1]);front=perf_counter()-start
            if tuple(wave.shape)!=(rec['frames'],1) or rate!=16000:raise ValueError('Native mono signal expected')
            results={}
            for k,(model,frontend,_) in models.items():
                if frontend!=models['baseline'][1]:raise ValueError('Different shared audio frontend')
                generator=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(('2026|mcorec|'+target).encode()).digest()[:8],'little'))
                start=perf_counter()
                with torch.inference_mode():
                    pred=model(x[None],generator=generator)
                    count,activity=decode_segments(pred,len(wave)/rate,frontend.frame_shift/1000,.5,.5)
                results[k]=dict(first_stop=count,model_s=perf_counter()-start,segments=activity,
                    existence_probabilities=pred['existence_logits'][0].sigmoid().tolist())
            item=dict(session=target,protocol_sha256=digest(protocol),audio_sha256=digest(audio),audio_seconds=len(wave)/rate,
                audio_frontend_s=front,profiles=results)
            temp=saved.with_suffix('.partial');temp.write_text(json.dumps(item)+'\n');temp.replace(saved)
        item=json.loads(saved.read_text())
        if item['protocol_sha256']!=digest(protocol):raise ValueError('Prediction protocol mismatch')
        for k,v in item['profiles'].items():
            n=truth[target]['target_participants'];delta=v['first_stop']-n
            rows.append(dict(session=target,profile=k,participants=n,first_stop=v['first_stop'],count_difference=delta,
                             absolute_difference=abs(delta),exact_roster_match=delta==0,
                             elapsed_s=item['audio_frontend_s']+v['model_s'],audio_seconds=item['audio_seconds'],prediction_sha256=digest(saved)))
        print('evaluated',target,flush=True)
    table=pd.DataFrame(rows)
    if len(table)!=268 or table.duplicated(['session','profile']).any():raise ValueError('Wrong test coverage')
    path=OUT/'scores.csv';table.to_csv(path,index=False)
    groups=[]
    for profile,group in table.groupby('profile'):
        g=group.sort_values('session');vals=g[['exact_roster_match','absolute_difference','count_difference']].to_numpy(dtype=float)
        boot=vals[np.random.default_rng(2026).integers(0,len(g),(2000,len(g)))].mean(axis=1)
        groups.append(dict(profile=profile,exact_matches=int(g.exact_roster_match.sum()),mean_absolute_difference=float(g.absolute_difference.mean()),
            bias=float(g.count_difference.mean()),recording_bootstrap_CI95=np.quantile(boot,[.025,.975],axis=0).tolist(),
            RTF=float(g.elapsed_s.sum()/g.audio_seconds.sum())))
    lab=[r for r in roster if r['identity_agreement'] is not None]
    summary=dict(test_sessions=len(truth),labelled_sessions=len(lab),full_labelled_identity_agreements=sum(r['identity_agreement'] for r in lab),
        UEM_labelled_identity_agreements=sum(r['active_UEM_identity_agreement'] for r in lab),conditions=groups,rows=len(table),
        protocol_sha256=digest(protocol),source_table_sha256=digest(path),
        interpretation='Target participant count defines this benchmark. Its agreement with labelled active identities in train/dev provides a calibration check. A target may be silent in test, and a non-target bystander may speak. No ground-truth diarization or active-count measure is inferred from missing test transcripts.')
    fig,ax=plt.subplots(figsize=(6.1,2.75),layout='constrained')
    for k,colour,mark in zip(PROFILES,['#325b79','#548879','#ac7948','#795678'],['o','s','^','D']):
        points=table[table.profile==k].groupby('participants').first_stop.mean()
        ax.plot(points.index,points.values,color=colour,marker=mark,lw=1.2,ms=4,label={'baseline':'Decoupled TA','hybrid_alpha1':'Hybrid TA α=1','hybrid_alpha2':'Hybrid TA α=2','eda_baseline':'Decoupled EDA'}[k])
    ax.plot([2,8],[2,8],ls=':',color='#414141',lw=1,label='Roster agreement')
    sizes=table[table.profile=='baseline'].participants.value_counts()
    ax.set_xticks(sorted(sizes.index),[f'{n}\n({sizes[n]})' for n in sorted(sizes.index)])
    ax.set(xlabel='Target participants (test recordings)',ylabel='Mean predicted speakers',ylim=(-.15,8.4))
    ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,ncols=2,fontsize=7)
    save(fig,'mcorec_target_roster','Audio-only first-stop counts versus publisher-listed target participants in all 67 available MCoRec evaluation recordings. Numbers under the roster size give recording counts. Each marker is the within-roster mean prediction. Lines connect observed strata. Test participant IDs lack time-stamped speech labels. Agreement with the participant roster is a different estimand from exact active-speaker count. The CSV retains all 268 session/model measurements.',table)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    main()
