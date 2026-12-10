"""Fold metric rows into four-part evaluation units and attach raw evaluation progress."""
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

FIELDS=('model','checkpoint','dataset','condition')
NUMBERS=('published','observed','delta','independent_observed','independent_minus_published','absolute_tolerance')
WORKERS={'ami.py','community_benchmark.py','e2e_diarize_speech.py','phasecoder_rsl_dev.py','spatex_figure2.py',
         'arraydps_spatial.py','main.py','train.py','moss.py','dicow_bounded_gpu.py','dixtral_acoustic_cache.py',
         'dixtral_decoder_offload.py','moss_release_eval.py','spatex_recovered_table.py'}
EXPECTED=dict(community=12,diarizen=16,dicow=20,nemotron=32,lseend=17,moss=5,spatex=12,dixtral=10,phasecoder=7,arraydps=18)


def encoded(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def workers(root):
    found={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv=[os.fsdecode(a) for a in (proc/'cmdline').read_bytes().split(b'\x00') if a]
            if not argv or not argv[0].startswith(str(root/'env')+'/') or not Path(argv[0]).name.startswith('python'):
                continue
            if (proc/'comm').read_text().strip()=='pt_data_worker':
                continue
            script=next((a for a in argv[1:] if a.endswith('.py')),None)
            if script is None or Path(script).name not in WORKERS or '--score' in argv:
                continue
            # Working directories identify Hydra decodes whose output path is absent from argv.
            output_paths=[a.partition('=')[2] for a in argv if a.startswith(
                ('training.output_dir=','hydra.run.dir=','out_rttm_dir=','diarizer.out_dir='))]
            if Path(script).name=='spatex_recovered_table.py':
                if '--check-recovery' in argv:
                    continue
                subset=argv[argv.index(script)+1]
                device=argv[argv.index('--device')+1]
                count=argv[argv.index('--count')+1]
                branch='table-default-batch-' if '--default-batch' in argv else 'table-'
                output_paths.append(str(root/'outputs/spatex-recovered-seed'/(branch+device)/subset/count))
            found[int(proc.name)]=(argv+output_paths,os.readlink(proc/'cwd'))
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    return found


def candidates(row,out):
    model,ds,condition=row['model'],row['dataset'],row['condition']
    named={str(row[k]).split('/')[0] for k in ('evidence','independent') if row[k] and not str(row[k]).startswith('evidence/')}
    if model=='community':
        corpus={'AliMeeting test channel 1':'alimeeting','VoxConverse v0.3 test':'voxconverse','MSDWild few.val':'msdwild'}.get(ds)
        if corpus:
            named.update('community-benchmark-'+prefix+corpus for prefix in ('','independent-'))
    elif model=='diarizen' and row['evidence']:
        key=row['evidence'].replace('diarizen-v2-','',1) if row['evidence'].startswith('diarizen-v2-') else row['evidence'].removeprefix('diarizen-')
        prefix='diarizen-v2-' if row['evidence'].startswith('diarizen-v2-') else 'diarizen-'
        named.add(prefix+'independent-'+key)
    elif model=='dicow':
        for name in list(named):
            named.update((name+'-native',name.replace('dicow-','dicow-independent-',1).removesuffix('-ctc')+'-native'))
    elif model=='moss':
        named.update({'AISHELL-4':['moss-aishell-original','moss-aishell-original-independent'],
                      'AliMeeting':['moss-ali-mean','moss-alimeeting-independent'],
                      'Podcast':['moss-google','moss-google-independent']}.get(ds,()))
    elif model=='phasecoder' and '1.5M' not in condition:
        named.add(row['evidence']+'-independent')
    elif model=='spatex' and condition.startswith('4ch fixed') and 'fixed-array training' not in condition:
        degrees=int(condition.split()[-2]) if condition.endswith(' deg') else 0
        offsets={degrees,-degrees}
        named.difference_update(('spatex-figure2-cpu','spatex-figure2-cuda'))
        named.update(f'spatex-figure2-{device}/offset-{offset:+d}' for device in ('cuda','cpu') for offset in offsets)
        named.update(f'spatex-recovered-doa-{device}-1_4ch_fixed/offset-{offset:+d}'
                     for device in ('cuda','cpu') for offset in offsets)
    elif model=='dixtral':
        if ds=='NSF-QA eval':
            named.update(('dixtral-native-qa','dixtral-native-qa-independent'))
            if 'summary' in condition:
                named.add('dixtral-qa-native-batch-1428-cpu')
        else:
            from dixtral_asr_runs import datasets
            key=next(k for k,v in datasets.items() if v==ds)
            named.update('dixtral-asr-'+key+'-'+role for role in ('primary','independent'))
            named.update('dixtral-asr-torch210-'+key+'-'+role for role in ('primary','independent'))
    elif model=='arraydps':
        table=int(condition.split(',')[0].split()[-1])
        named={'arraydps-table'+str(table)+'-'+role for role in ('primary','independent')}
    elif model=='nemotron':
        channel={'NOTSOFAR1 SC':'nsf-sc','AliMeeting Test Near':'ali-near'}.get(ds)
        if channel:
            named.update('nemo-'+prefix+channel+'-'+condition.split()[0] for prefix in ('','independent-'))
    if model=='spatex' and condition in ('4ch fixed','2–8 matched'):
        subset='1_4ch_fixed' if condition=='4ch fixed' else '3_var_match'
        named.update(f'spatex-recovered-seed/table-{run}/{subset}/500'
                     for run in ('cpu','cuda','default-batch-cpu','default-batch-cuda'))
    return [out/n for n in sorted(named) if n and (out/n).is_dir()]


def progress(folder):
    if folder.name=='500' and folder.parents[2].name=='spatex-recovered-seed':
        return 'recovered-seed scenes with raw output',sum(1 for _ in (folder/'waveforms').glob('[0-9]'*6+'.npz'))
    if (folder.parent.name in ('spatex-figure2-cpu','spatex-figure2-cuda') or
            folder.parent.name.startswith('spatex-recovered-doa-')) and folder.name.startswith('offset-'):
        count=sum(1 for _ in (folder/'waveforms').glob('[0-9]'*6+'.npz'))
        return ('regenerated scenes with saved model waveforms',count) if count else None
    if folder.name.startswith('nemo-') and (folder/'audio.jsonl').is_file():
        count=sum(1 for _ in (folder/'rttm').glob('*.rttm'))
        return ('output RTTMs',count) if count else None
    if folder.name in ('phase-rsl-dev-fractional','phase-rsl-dev-fractional-independent'):
        database=folder/'probabilities.sqlite3'
        if database.is_file():
            with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
                count=db.execute('SELECT count(*) FROM recordings').fetchone()[0]
            return 'raw development recordings with saved probabilities',count
    if folder.name.startswith('moss-'):
        # Native outputs use JSON. Early CLI runs use a text file and log per recording.
        stems={p.stem for stem in ('val_*','R8*','L_R*') for ext in ('json','txt')
               for p in folder.glob(stem+'.'+ext) if '.' not in p.stem}
        if stems:
            return 'transcripts',len(stems)
    if folder.name.startswith('dixtral-native-qa'):
        count=sum(len(json.loads(p.read_bytes())['batch_starts']) for p in folder.glob('group-*/completed.json'))
        if count:
            return 'completed four-question batches',count
    patterns=(('group-*/attempt-*/completed.json','completed groups'),
              ('[0-9][0-9][0-9][0-9]/trial*/recordings.json','completed diffusion trials'),
              ('*.SpeakerDiarization.Benchmark.test/rttm/*.rttm','output RTTMs'),
              ('L_R*.txt','transcripts'),('R8*.txt','transcripts'))
    for pattern,label in patterns:
        count=sum(1 for _ in folder.glob(pattern))
        if count:
            return label,count
    file=folder/'recordings.json'
    if file.is_file():
        data=json.loads(file.read_bytes())
        if isinstance(data,list) and data:
            return 'recording receipts',len(data)
    return None


def evaluate(rows,root):
    by_unit=defaultdict(list)
    for row in rows:
        by_unit[tuple(row[k] for k in FIELDS)].append(row)
    processes=workers(root)
    checked=datetime.now(timezone.utc).isoformat(timespec='seconds')
    table=[]
    for key,group in by_unit.items():
        assert len({r['metric'] for r in group})==len(group)
        row=group[0]
        legacy={r['status'] for r in group}
        measured=any(r[k] not in ('',None) for r in group for k in ('observed','independent_observed'))
        independent=all(r[k] not in ('',None) for r in group for k in ('observed','independent_observed'))
        folders=candidates(row,root/'outputs')
        activity={}
        pids=set()
        for folder in folders:
            paths=[str(folder),str(folder)+'/']
            for pid,(argv,cwd) in processes.items():
                if cwd==paths[0] or cwd.startswith(paths[1]) or any(a==paths[0] or a.startswith(paths[1]) for a in argv):
                    pids.add(pid)
            evidence=progress(folder)
            if evidence:
                activity[str(folder.relative_to(root/'outputs'))]=dict([evidence])
        if legacy=={'FULLY_REPRODUCED'}:
            assert independent
            status='PASS'
        elif legacy<={'FULLY_REPRODUCED','PROVISIONAL'}:  # independent audit 2026-11-28: inside tolerance, equivalence not shown
            status='PROVISIONAL'
        elif 'BLOCKED' in legacy:
            status='BLOCKED'
        elif 'PROTOCOL_UNVERIFIED' in legacy or 'AWAITING_NATIVE_BENCHMARK' in legacy:
            status='PROTOCOL_UNVERIFIED'
        elif legacy.intersection(('SCORE_MISMATCH','INDEPENDENT_MISMATCH')):
            status='MISMATCH'
        elif pids:
            status='RUNNING'
        elif measured or activity:
            status='PARTIAL'
        else:
            status='NOT_STARTED'
        scores={}
        for r in group:
            v={k:float(r[k]) if r[k] not in ('',None) else None for k in NUMBERS}
            for k in ('first_within_tolerance','independent_within_tolerance'):
                v[k]=None if r[k] in ('',None) else str(r[k])=='True'
            if status=='PASS':
                assert v['first_within_tolerance'] is True and v['independent_within_tolerance'] is True
            scores[r['metric']]=v
        table.append(dict(zip(FIELDS,key),status=status,full_split_value_available=measured,
                          all_metrics_in_both_runs=independent,metrics=encoded(scores),
                          metric_statuses=encoded(sorted(legacy)),observed_output_counts=encoded(activity),
                          inference_pids_at_snapshot=encoded(sorted(pids)),snapshot_utc=checked,
                          evidence=encoded(sorted({r[k] for k in ('evidence','independent') for r in group if r[k]})),
                          notes=' '.join(dict.fromkeys(r['notes'] for r in group if r['notes']))))
    assert {m:sum(r['model']==m for r in table) for m in EXPECTED}==EXPECTED
    return table


def representative_table(rows,summary,evidence):
    """Select declared comparison conditions by identity, independent of measured values."""
    choices={
        'community':('AMI test','sdm',('DER_percent',),'AMI SDM DER (%)'),
        'diarizen':('AMI SDM','WavLM Large 80%, 16 s, 2-speaker overlap',('DER_percent',),'AMI SDM 2-overlap DER (%)'),
        'dicow':('AMI IHM-mix','oracle tcpWER, 5 s collar',('tcpWER_percent',),'AMI IHM oracle tcpWER (%)'),
        'nemotron':('AMI Test MHM','30.4 s',('DER_percent',),'AMI MHM 30.4 s DER (%)'),
        'lseend':('AMI eval','mixed headsets, 8 kHz, no median filter',('DER_percent',),'AMI 시험 DER (%)'),
        'moss':('Movies','Table 2, Movies prompt',('CER_percent','cpCER_percent'),'Movies CER · cpCER (%)'),
        'spatex':('LibriSpeech test-clean, 500 generated mixtures','2–8 matched',('reference_scale_invariant_signal_noise_ratio_i',),'재생성 matched SI-SNRi (dB)'),
        'dixtral':('NSF-QA eval','far-field, QA fine-tuned, speaker summary',('ROUGE-L',),'NSF-QA 요약 ROUGE-L'),
        'arraydps':('Spatialized WSJ0-2Mix test','Table 2, ArrayDPS-A-ML highest mixture reconstruction SNR, mics 1/2/3/4',
                    ('SI_SDR_dB',),'Table 2, 4마이크 분리 SI-SDR (dB)'),
    }
    names=dict(community='pyannote Community-1',diarizen='DiariZen',dicow='DiCoW v3.3 Turbo',
               nemotron='NVIDIA Nemotron 3 Diarization',lseend='LS-EEND',moss='MOSS-Transcribe-Diarize',
               spatex='SPATEX',dixtral='Dixtral (QA)',phasecoder='PhaseCoder',arraydps='ArrayDPS')
    lines=['| Model | Total | Measured | Independent | PASS | Published | Reproduced | Delta | Status |',
           '|---|---:|---:|---:|---:|---|---|---|---|']
    def fmt(values,signed=False):
        return ' · '.join('—' if v in ('',None) else format(float(v),'+.5f' if signed else '.5f').rstrip('0').rstrip('.') for v in values)
    for s in summary:
        m=s['model']
        if m in choices:
            ds,cond,metrics,label=choices[m]
            selected=[next(r for r in rows if (r['model'],r['dataset'],r['condition'],r['metric'])==(m,ds,cond,k)) for k in metrics]
            target,left,right=([r[k] for r in selected] for k in ('published','observed','independent_observed'))
        else:
            assert m=='phasecoder'
            d=json.loads((evidence/'inputs/phase-static-tracked-geometry.json').read_bytes())
            label='LOCATA 실측 마이크 좌표, 31건 진단 MAE (°) · Acc@10 (%)'
            target=[7.44,86.96]
            left,right=([run['averages'][k] for k in
                         ('external_vad_37_class_MAE_deg','external_vad_37_class_Acc10_percent')] for run in d['runs'])
        if m=='spatex':
            proof=evidence/'inputs/spatex-recovered-table-comparison.json'
            if proof.is_file():
                subset=json.loads(proof.read_bytes())['subsets']['3_var_match']
                metric='reference_scale_invariant_signal_noise_ratio_i'
                prefix='default-batch-' if 'default-batch-cuda_500' in subset else ''
                if prefix+'cuda_500' in subset:
                    # A corrected-seed primary value must only be paired with the same generator in the repeat.
                    measured=subset[prefix+'cuda_500']
                    label=f"교정된 생성 규칙, 배치 {measured['eval_batch_size']}, matched SI-SNRi (dB)"
                    assert measured['scenes']==500
                    left=[measured['metrics'][metric]['reproduced']]
                    right=[None]
                    if prefix+'cpu_500' in subset:
                        repeat=subset[prefix+'cpu_500']
                        assert repeat['scenes']==500 and repeat['eval_batch_size']==measured['eval_batch_size']
                        right=[repeat['metrics'][metric]['reproduced']]
        deltas=lambda v:[None if obs in ('',None) else float(obs)-float(ref) for ref,obs in zip(target,v,strict=True)]
        lines.append(f"| {names[m]} | {s['units']} | {s['units_with_any_full_split_measurement']} | "
                     f"{s['units_with_all_metrics_measured_twice']} | {s['fully_reproduced_units']} | {label} {fmt(target)} | "
                     f"{fmt(left)} / {fmt(right)} | {fmt(deltas(left),True)} / {fmt(deltas(right),True)} | {s['model_status']} |")
    return lines
