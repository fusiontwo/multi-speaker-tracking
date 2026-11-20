"""Build evidence tables and scientific figures without treating missing runs as success."""
import argparse
import csv
import fcntl
import html
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import ROOT,dump,load_manifest
from .metrics import paired_cluster_ci

def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default

def jsonlines(path):
    if not Path(path).exists():return []
    text=Path(path).read_text();lines=text.splitlines()
    if text and not text.endswith('\n'):lines=lines[:-1]  # writer may be appending its final row
    return [json.loads(l) for l in lines if l.strip()]

def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})

def speaker_diagnostics(metrics):
    counts=[s['n_words'] for s in metrics.get('per_speaker_cpwer',[])];total=sum(counts)
    return dict(worst_speaker_wer=metrics.get('worst_speaker_wer'),
        worst_performance_quintile_mean_wer=metrics.get('worst_performance_quintile_mean_wer'),
        worst_speaker_minimum_words=50,
        maximum_speaker_word_share=max(counts)/total if total else None,
        minimum_speaker_word_share=min(counts)/total if total else None)

def result_highlights(tables):
    """Readable descriptive summaries; the paired CI tables remain authoritative."""
    rows=[]
    def add(experiment,condition,n,metric,value,aggregation):
        rows.append(dict(experiment=experiment,condition=condition,n=n,metric=metric,
                         value=value,aggregation=aggregation))
    groups=defaultdict(list)
    for r in tables['libricss_official_summary']:
        if r['split']=='test':groups[r['method']].append(r)
    for method,rs in sorted(groups.items()):
        words=sum(r['reference_words'] for r in rs)
        if words:add('LibriCSS test',method,sum(r['n_segments'] for r in rs),'WER (%)',
                     100*sum(r['errors'] for r in rs)/words,'공식 SCTK 오류 수 / 전체 정답 단어 수')
    for method,key in [('ECAPA/AHC','diarization'),('Community-1','community1')]:
        rs=[r for r in tables[key] if r.get('count')=='unknown' and
            (r.get('dataset')=='notsofar_test' or r.get('split')=='test')]
        for metric in ['der','cpwer']:
            if rs:add('NOTSOFAR test',method,len(rs),metric+' (%)',100*float(np.mean([r[metric] for r in rs])),
                      '장치 녹음별 단순 평균; 화자 수 미제공; CI는 회의 단위')
    for capacity in [False,True]:
        rs=[r for r in tables['sortformer'] if r['split']=='test' and r['capacity_exceeded']==capacity]
        for metric in ['der','cpwer']:
            if rs:add('NOTSOFAR test','SortFormer '+('N>4' if capacity else 'N<=4'),len(rs),metric+' (%)',
                      100*float(np.mean([r[metric] for r in rs])),'4개 화자 슬롯; 용량별 장치 녹음 단순 평균')
    for method in sorted({r['method'] for r in tables['target_extraction']}):
        rs=[r for r in tables['target_extraction'] if r['method']==method and not r['target_present']]
        if rs:add('A3 target absent',method,len(rs),'false extraction (%)',
                  100*float(np.mean([r['false_extraction'] for r in rs])),
                  '출력/입력 파워 > -20 dB; 5개 화자 조합을 반복 사용한 파일럿')
    for key,experiment,condition_key,metric in [
        ('audio_language','C3 ALM','condition','cpwer'),('fusion','D A/S/L','condition','cpwer')]:
        for condition in sorted({r[condition_key] for r in tables[key]}):
            rs=[r for r in tables[key] if r[condition_key]==condition]
            add(experiment,condition,len(rs),'cpWER (%)',100*float(np.mean([r[metric] for r in rs])),
                '동일한 20초 개발 구간별 평균; 모델 용량 차이 포함')
    return rows

def run(args):
    root=Path(args.run).resolve();out=root/'report';out.mkdir(parents=True,exist_ok=True)
    report_lock=(out/'report.lock').open('w')
    try:fcntl.flock(report_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    tables={};official=[]
    tables['paired_experiment_statistics']=read(root/'paired_statistics/contrasts.json',[])
    tables['pilot_precision_planning']=read(root/'paired_statistics/pilot_precision.json',[])
    for split in ['dev','test']:
        for p in (root/f'libricss_official_{split}').glob('*/*/*/result.json'):
            r=read(p.with_name('result_v2.json')) if p.with_name('result_v2.json').exists() else read(p)
            if r.get('ctm_preprocessing')!='punctuation_stripped_v2':continue
            r['split']=split;official.append(r)
    tables['libricss_official_segments']=official
    summary=[];groups=defaultdict(list)
    for r in official:groups[(r['split'],r['condition'],r['method'])].append(r)
    for (split,condition,method),rows in groups.items():
        words=sum(r['n_words'] for r in rows);errors=sum(r['errors'] for r in rows)
        summary.append(dict(split=split,condition=condition,method=method,n_segments=len(rows),
            reference_words=words,errors=errors,wer=errors/words if words else None,
            asr_seconds=sum(r['asr_seconds'] for r in rows),separation_seconds=sum(r['separation_seconds'] for r in rows)))
    tables['libricss_official_summary']=summary
    paired=[]
    keyed={(r['session'],r['segment'],r['method']):r for r in official}
    for r in official:
        if r['method']=='raw_mono':continue
        raw=keyed.get((r['session'],r['segment'],'raw_mono'))
        if raw:paired.append(dict(split=r['split'],condition=r['condition'],method=r['method'],cluster=r['cluster'],delta_wer=r['wer']-raw['wer']))
    ci=[]
    for key in sorted({(r['split'],r['condition'],r['method']) for r in paired}):
        subset=[r for r in paired if (r['split'],r['condition'],r['method'])==key]
        ci.append(dict(zip(['split','condition','method'],key),**paired_cluster_ci(subset,'delta_wer','cluster')))
    tables['libricss_paired_cluster_ci']=ci
    diar=[]
    for dataset in ['notsofar_dev','notsofar_test','mcorec_dev']:
        for p in (root/dataset).glob('*/result.json'):
            r=read(p)
            for count,metrics in r['metrics'].items():
                diar.append(dict(dataset=dataset,session=r['session'],cluster=r['cluster'],count=count,
                    der=metrics['der'],miss=metrics['miss'],false_alarm=metrics['false_alarm'],confusion=metrics['confusion'],
                    jer=metrics['jer'],n_speakers=metrics['n_reference_speakers'],speaker_count_error=metrics['speaker_count_error'],
                    id_switches=metrics['id_switches'],overlap_recall=metrics['overlap_speaker_recall'],
                    O_total=metrics['O_total'],O_speech=metrics['O_speech'],cpwer=metrics['cpwer']['error_rate'],
                    tcpwer=metrics['tcpwer']['error_rate'],seconds=r['costs'][count]['seconds']+r['asr_seconds'],**speaker_diagnostics(metrics)))
    tables['diarization']=diar
    sortformer=[]
    for split in ['dev','test']:
        for p in (root/f'sortformer_{split}').glob('*/result.json'):
            r=read(p);m=r['metrics']
            sortformer.append(dict(split=split,session=r['session'],cluster=r['cluster'],capacity_exceeded=r['capacity_exceeded'],capacity=4,
                der=m['der'],jer=m['jer'],miss=m['miss'],false_alarm=m['false_alarm'],confusion=m['confusion'],
                n_reference_speakers=m['n_reference_speakers'],speaker_count_error=m['speaker_count_error'],
                cpwer=m.get('cpwer',{}).get('error_rate'),tcpwer=m.get('tcpwer',{}).get('error_rate'),
                seconds=r['seconds'],rtf=r['rtf'],cost_scope='SortFormer inference only, common ASR excluded',**speaker_diagnostics(m)))
    tables['sortformer']=sortformer
    community=[]
    for split in ['dev','test']:
        for p in (root/f'community_{split}').glob('*/result.json'):
            r=read(p)
            for count,m in r['metrics'].items():
                community.append(dict(split=split,session=r['session'],cluster=r['cluster'],count=count,
                    der=m['der'],jer=m['jer'],miss=m['miss'],false_alarm=m['false_alarm'],confusion=m['confusion'],
                    n_reference_speakers=m['n_reference_speakers'],speaker_count_error=m['speaker_count_error'],
                    id_switches=m['id_switches'],overlap_recall=m['overlap_speaker_recall'],
                    cpwer=m['cpwer']['error_rate'],tcpwer=m['tcpwer']['error_rate'],
                    seconds=r['costs'][count]['seconds'],rtf=r['costs'][count]['rtf'],
                    gpu_energy_joules=r['costs'][count].get('gpu_energy_joules'),
                    cost_scope='Community-1 inference only, common ASR excluded',**speaker_diagnostics(m)))
    tables['community1']=community
    notsofar_asr=[]
    for p in (root/'notsofar_official_asr').glob('*/*.json'):
        r=read(p);m=r['tc_orc_wer']
        notsofar_asr.append(dict(session=r['session'],meeting=r['meeting'],split=r['split'],device_channels=r['device_channels'],
            tc_orc_wer=m['error_rate'],errors=m['errors'],reference_words=m['length']))
    tables['notsofar_official_asr']=notsofar_asr
    realman=[]
    for p in (root/'realman_localization').glob('*/result.json'):
        r=read(p)
        for condition,c in r['conditions'].items():
            m=c['metrics']['active_frames']
            realman.append(dict(session=r['session'],split=r['split'],room=r['room'],state=r['state'],condition=condition,
                **m,seconds=c['seconds'],rtf=c['rtf'],distance_m=r['distance_mean_m'],elevation_degrees=r['elevation_mean_degrees']))
    tables['realman_localization']=realman
    actual_errors=[]
    for p in (root/'real_error_detection').glob('*/*.json'):
        r=read(p)
        if 'context' not in r:continue
        actual_errors.append({k:r[k] for k in ['case','meeting','context','valid_response','scored_issue_count','localized_true_positives','false_positives','reference_events','precision','recall','negative_control_false_positive','action']})
    tables['real_error_detection']=actual_errors
    counterfactual=[]
    for p in (root/'clean_counterfactual').glob('*/*.json'):
        r=read(p)
        if 'condition' not in r:continue
        m=r['metrics'];response=r['response']
        counterfactual.append(dict(case=r['case'],condition=r['condition'],wer=m['wer'],cpwer=m['cpwer']['error_rate'],
            unsupported_insertion_proxy=m['unsupported_insertion_proxy'],counterfactual_token_copied=r['counterfactual_token_copied'],
            seconds=response['seconds'],gpu_energy_joules=response.get('gpu_energy_joules')))
    tables['clean_counterfactual']=counterfactual
    for name in ['wolf_identity','clean_identity']:
        data=read(root/name/'summary.json',{});tables[name]=data.get('conditions',[])
    tse=jsonlines(root/'target_extraction/trials.jsonl');flat=[]
    for r in tse:
        for method,m in r['metrics'].items():
            flat.append(dict(repeat=r['repeat'],K=r['K'],SIR=r['SIR'],target_present=r['target_present'],
                enrollment_seconds=r['enrollment_seconds'],method=method,si_sdri=m['si_sdri'],
                target_wer=m['target_wer']['wer'] if m['target_wer'] else None,
                output_input_power_db=m['output_input_power_db'],false_extraction=m['target_absent_false_extraction']))
    tables['target_extraction']=flat
    text=[]
    text_baseline={r['session']:r for r in diar if r['dataset']=='notsofar_dev' and r['count']=='unknown'}
    for p in (root/'text_correction/C1_metrics').glob('*/*.json'):
        r=read(p);row={k:v for k,v in r.items() if k not in ['cpwer','tcpwer']}
        base=text_baseline.get(r['session'],{})
        row.update(cpwer_before=base.get('cpwer'),tcpwer_before=base.get('tcpwer'),
                   cpwer_after=r.get('cpwer',{}).get('error_rate'),
                   tcpwer_after=r.get('tcpwer',{}).get('error_rate'))
        text.append(row)
    tables['text_correction']=text
    injection=[]
    for p in (root/'text_correction/C2').glob('*.json'):
        r=read(p);proposal=r.get('proposed_content_wer')
        injection.append(dict(session=r['session'],error=r['injected_error'],context=r['context'],
            detection_type_correct=r['detection_type_correct'],localized_detection=r.get('localized_detection'),
            proposed_speaker_correct=r.get('proposed_speaker_correct'),proposed_content_wer=proposal['wer'] if proposal else None,
            negative_control_false_positive=r.get('negative_control_false_positive'),
            acoustically_verified_recovery=False))
    tables['controlled_error_detection']=injection
    audio=[]
    for p in (root/'audio_language').glob('*/*.json'):
        r=read(p)
        if not isinstance(r,dict) or 'condition' not in r or 'metrics' not in r:continue
        m=r['metrics'];audio.append(dict(case=r['case']['id'],condition=r['condition'],wer=m['wer'],
            cpwer=m['cpwer']['error_rate'],unsupported_insertion_proxy=m['unsupported_insertion_proxy'],
            reference_speaker_count=m['reference_speaker_count'],claimed_speaker_count=m['claimed_speaker_count'],
            seconds=r.get('seconds',r.get('response',{}).get('seconds')),misleading_token_copied=r.get('misleading_token_copied'),
            overlapped_word_recall=m.get('overlapped_word_recall'),overlapped_word_reference_count=m.get('overlapped_word_reference_count'),
            claimed_speaker_count_exact=m.get('claimed_speaker_count_exact'),derived_speaker_count_exact=m.get('derived_speaker_count_exact'),
            lexical_supported_correct=m.get('lexical_supported_correct'),lexical_wrong_speaker=m.get('lexical_wrong_speaker'),
            lexical_unsupported_insertions=m.get('lexical_unsupported_insertions'),lexical_missed=m.get('lexical_missed'),
            gpu_energy_joules=r.get('gpu_energy_joules',r.get('response',{}).get('gpu_energy_joules')),
            peak_torch_allocated_bytes=r.get('peak_torch_allocated_bytes',r.get('response',{}).get('peak_torch_allocated_bytes'))))
    tables['audio_language']=audio
    spatial=jsonlines(root/'measured_rir_spatial/trials.jsonl')
    tables['spatial']=[{k:v for k,v in r.items() if k not in ['asr','reference_text']} for r in spatial]
    temporal=[]
    for p in (root/'session_factorial').glob('*/result.json'):
        r=read(p)
        for condition,m in r['metrics'].items():temporal.append(dict(id=r['id'],repeat=r['repeat'],N=r['N'],K=r['K'],O=r['O'],SIR=r['SIR'],condition=condition,
            **{k:m[k] for k in ['der','miss','false_alarm','confusion','jer','speaker_count_error','id_switches','overlap_speaker_recall','seconds','rtf']}))
    tables['temporal_factorial']=temporal
    fusion=[];speaker_rows=[];pairwise=[]
    for p in (root/'fusion').glob('*/result.json'):
        r=read(p)
        pairwise.extend(dict(case=r['case'],meeting=r['meeting'],**pair) for pair in r.get('pairwise_recovery',[]))
        for cond,m in r['conditions'].items():fusion.append(dict(case=r['case'],meeting=r['meeting'],condition=cond,
            cpwer=m['cpwer']['error_rate'],tcpwer=m['tcpwer']['error_rate'],conditional_recovery=m['conditional_recovery'],
            damage_rate=m['damage_rate'],seconds=m['seconds'],oracle_selective_successes=r['oracle_selective_successes'],
            missing_utterance_recovery_recall=m.get('missing_utterance_recovery_recall'),
            baseline_content_missing_utterances=m.get('baseline_content_missing_utterances')))
        for cond,m in r['conditions'].items():
            for s in m.get('per_speaker_cpwer',[]):speaker_rows.append(dict(meeting=r['meeting'],condition=cond,**s))
    tables['fusion']=fusion
    tables['fusion_pairwise_recovery']=pairwise
    grouped=defaultdict(list)
    for s in speaker_rows:grouped[(s['meeting'],s['condition'],s['speaker'])].append(s)
    speaker_aggregate=[]
    for (meeting,condition,speaker),ss in grouped.items():
        n=sum(s['n_words'] for s in ss);errors=sum(s['errors'] for s in ss)
        speaker_aggregate.append(dict(meeting=meeting,condition=condition,speaker=speaker,words=n,errors=errors,wer=errors/n if n else None,eligible=n>=50))
    tables['fusion_speaker_wer']=speaker_aggregate
    worst=[]
    for condition in sorted({s['condition'] for s in speaker_aggregate}):
        eligible=sorted((s['wer'] for s in speaker_aggregate if s['condition']==condition and s['eligible']),reverse=True)
        worst.append(dict(condition=condition,minimum_words=50,eligible_speaker_meeting_pairs=len(eligible),
            worst_wer=max(eligible) if eligible else None,worst_performance_quintile_mean_wer=float(np.mean(eligible[:max(1,int(np.ceil(len(eligible)*.2)))])) if eligible else None))
    tables['fusion_worst_speaker']=worst
    pair_ci=[]
    baseline={r['case']:r for r in fusion if r['condition']=='None'}
    for condition in sorted({r['condition'] for r in fusion}):
        rows=[dict(cluster=r['meeting'],delta=float(r['cpwer'])-float(baseline[r['case']]['cpwer'])) for r in fusion if r['condition']==condition and r['case'] in baseline]
        pair_ci.append(dict(experiment='D',condition=condition,metric='cpWER minus None',**paired_cluster_ci(rows,'delta','cluster')))
    for context,confidence in sorted({(r['context'],r['confidence']) for r in text}):
        rows=[dict(cluster=r['meeting'],delta=r['wder_after']-r['wder_before']) for r in text
              if r['context']==context and r['confidence']==confidence and r['wder_before'] is not None and r['wder_after'] is not None]
        pair_ci.append(dict(experiment='C1',condition=f'{context}/confidence={confidence}',metric='matched-word speaker error minus frozen baseline',**paired_cluster_ci(rows,'delta','cluster')))
    baseline_audio={r['case']:r for r in audio if r['condition']=='T1_raw_mono'}
    for condition in sorted({r['condition'] for r in audio}):
        rows=[dict(cluster=r['case'].split('_mc_')[0],delta=float(r['cpwer'])-float(baseline_audio[r['case']]['cpwer'])) for r in audio
              if r['condition']==condition and r['case'] in baseline_audio]
        pair_ci.append(dict(experiment='C3',condition=condition,metric='cpWER minus T1 mono',**paired_cluster_ci(rows,'delta','cluster')))
    tables['paired_condition_ci']=pair_ci
    tables['result_highlights']=result_highlights(tables)
    for name,rows in tables.items():csvwrite(out/(name+'.csv'),rows)
    # Every guide requirement has an explicit disposition. A finished script is not a finished research agenda.
    coverage=[]
    def item(id,description,status,evidence,remaining=''):
        coverage.append(dict(id=id,description=description,status=status,evidence=evidence,remaining=remaining))
    state=read(root/'state.json',{})
    def status(job):return state.get(job,{}).get('status','pending')
    item('Priority1','LibriCSS official mono vs multichannel CSS',status('03_libricss_official_test'),len(official),'All official mini-sessions must finish before benchmark completion.')
    item('A1-clean','ECAPA clean identity full declared grid',status('07_clean_identity'),len(jsonlines(root/'clean_identity/trials.jsonl')),'N is enrollment inventory; a full temporal N-speaker factorial remains separate.')
    item('A1-WOLF','WOLF disjoint-half headmic robustness',status('06_wolf_identity'),len(jsonlines(root/'wolf_identity/trials.jsonl')),'Headmic purity and cross-session identities are not annotated; no clean or speaker-disjoint claim.')
    item('A1-similarity','Voice-similarity quantile analysis',status('07_clean_identity'),'Five seeded pairings in each of five enrollment-similarity quantiles','Pilot power assessment remains separate from the five-repeat minimum.')
    item('A2-ECAPA','VAD/ECAPA/AHC known vs unknown count, 0-ms overlap DER',status('05_notsofar_test'),len(diar),'Session/speaker/room-disjoint interpretation must follow release metadata.')
    item('A2-ASR-protocol','NOTSOFAR official-normalized 5-s tcORC-WER for shared mono ASR',status('05d_notsofar_official_asr'),len(notsofar_asr),'Declared raw-mono baseline, not a reproduction of the full challenge system; attributed tcpWER also reported per diarization model.')
    item('A2-Community1','pyannote Community-1 comparator',status('05c_community_test'),len(community),'Access granted and pinned model downloaded; regular overlapping diarization, known/unknown count, shared ASR.')
    item('A2-SortFormer','SortFormer comparator',status('05b_sortformer_test'),len(sortformer),'Official 4-slot checkpoint; all dev devices exceed capacity. Test has 195 in-capacity device recordings; report strata separately.')
    item('A3','SpeakerBeam vs blind extraction with absent-target controls',status('08_target_extraction'),len(tse),'Public 8-kHz two-speaker model; K=3 is a stress test, dev-clean is development data.')
    item('B1-level-RIR','Ten individual output checks, RIR/GCC/IPD/levels',status('11_uma_verification'),str(root/'hardware/sequential_summary.json'),'Report accepted outputs only; measured response includes playback/capture transducers.')
    item('B1-geometry','Measured DoA confusion/error/angular recall','blocked','No calibrated mic coordinates or USB-to-angle map','Do not infer positions from enumeration or nominal 4x4 geometry.')
    item('B1-moving-distance-room','0.3/1/2-m, moving/static, room/angle sweeps','blocked','Requires physical repositioning and measured geometry','Current fixed setup cannot execute these physical interventions remotely.')
    item('B2-methods','S0-S5 analytical/neural spatial comparisons',status('12_measured_rir_spatial'),len(spatial),'S4 uses Conformer neural masks; no SpatialNet comparison claimed.')
    item('B2-channel-controls','16/8/4/2, duplicated mono, magnitude, phase, mapping',status('12_measured_rir_spatial'),str(root/'measured_rir_spatial/protocol.json'),'16-channel ablations are analytical; neural checkpoint supports seven channels.')
    item('B3-P','Separation -> embedding -> global association','partial' if temporal else status('12b_temporal_factorial'),len(temporal),'20-second static synthetic sessions completed; full tracking, position crossing and trajectory continuity remain untested.')
    item('B3-moving-localization','RealMAN annotated moving/static source tracking',status('12c_realman_localization'),len(realman),'All 689 utterances in four fixed rooms; 9/32ch SRP-PHAT, framewise and causal track. Single-source localization is separate from multi-speaker identity association.')
    item('B3-Q','DoA-track -> embedding association','partial' if realman else 'pending','Annotated single-source RealMAN tracking added; multi-speaker global identity association remains untested','Do not treat one moving source as real multi-speaker diarization.')
    item('C1','Frozen-text speaker correction and context controls',status('09_text_correction'),len(text),'12 sampled predicted utterances per dev meeting; matching coverage reported with custom WDER.')
    item('C2-injection','Six injected errors plus clean negative controls',status('09_text_correction'),len(list((root/'text_correction/C2').glob('*.json'))),'Detection is separate from content recovery; not evidence of acoustic recovery.')
    item('C2-real-recovery','Real missing-utterance detection and acoustic re-verification',status('13b_real_error_detection'),len(actual_errors),'Reference-alignment missing/attribution proxies on real A-baseline errors; independent spatial-ASR success. No listening-adjudicated truth claimed.')
    item('C3','T0-T4, oracle transcript, misleading hint ALM comparison',status('10_audio_language'),len(audio),'Qwen2-Audio NF4, mono <=30 s; lexical grounding/overlap metrics are reference proxies, not a listening audit. GPU board energy excludes CPU energy.')
    item('C3-clean-counterfactual','Isolated-source ASR/ALM and correct/misleading hints',status('10b_clean_counterfactual'),len(counterfactual),'Complete clean source transcripts, measured response synthesis; recognizability is a model-based audibility proxy.')
    item('D-eight','All eight A/S/L conditions on common task',status('13_factorial_fusion'),len(fusion),'Different compute/model capacity, sampled 20-second dev windows; no pure causal claim.')
    item('D-router','Learned confidence/risk router on held-out test','future_work','Guide section 19 explicitly describes a future architecture hypothesis; D oracle bound is evaluated separately','Do not represent the proposed final architecture as an implemented system.')
    physical=read(root/'hardware/physical_gate.json',{})
    recheck=read(root/'hardware_recheck/physical_gate_v2.json',{})
    item('Tier3-gate-recheck','Playback mixer normalization and independent transfer-matched gate',('passed' if recheck.get('all_ten_outputs_verified') else 'failed_validation') if recheck else status('11b_uma_recheck'),recheck,'Historical fixed-template gate retained; one muted PCM output found before recheck; original mixers restored afterward.')
    item('Tier3-gate','Synchronized actual ten-source playback validity',('passed' if physical.get('all_ten_outputs_verified') else 'failed_validation') if physical else status('11_uma_verification'),physical,'Executing the validation is distinct from passing it. No ten-source physical ground truth is admitted after a failed gate.')
    item('Factorial-NKO','N={4,8,10}, K/O/SIR temporal session generation',status('12b_temporal_factorial'),len(temporal),'Exact imposed source support is reported separately from natural within-turn phonetic activity; static measured-response simulation only.')
    item('Statistics','Paired cluster bootstrap, error intersections, costs',status('14b_paired_statistics'),len(ci)+len(tables['paired_experiment_statistics']),'CI unit is meeting/source pairing/target identity as declared; pilot precision planning is not achieved power. Five synthetic pairings are a small pilot.')
    item('CrossDataset-MCoRec','Audio-only MCoRec cross-domain diarization',status('14_mcorec_cross_domain'),sum(r['dataset']=='mcorec_dev' for r in diar),'No video cues and no claim of 16-channel geometry.')
    item('Figures','Six requested figure families','partial','report/figures','Measured angular figures cannot be manufactured without geometry evidence.')
    dump(out/'coverage.json',dict(all_research_requirements_complete=False,requirements=coverage,updated=time.time()))
    csvwrite(out/'coverage.csv',coverage)
    dump(out/'summary.json',dict(tables={k:len(v) for k,v in tables.items()},all_research_requirements_complete=False,updated=time.time()))
    figures(out,tables)
    body=['<!doctype html><meta charset="utf-8"><title>A/S/L experiment evidence</title>',
          '<style>body{font:15px system-ui;max-width:1300px;margin:32px auto;padding:20px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}img{max-width:100%}code{word-break:break-all}</style>',
          '<h1>다중화자 A/S/L 실험 실행 기록</h1><p>원본 가이드 전체를 완료한 상태가 아닙니다. 실제 완료된 실행과 접근·측정 조건이 부족한 항목을 아래에 구분합니다. 실행 상태의 원본은 <a href="../state.json">state.json</a>입니다.</p>',
          '<p>예비 실행과 실패 기록은 보존했습니다. 공식 LibriCSS 점수와 보조 tcORC-WER는 서로 다른 표에 있습니다. 현재 데이터에 없는 각도·이동 정답, 모델 출력 또는 결과값을 생성하지 않았습니다.</p>',
          '<h2>주요 관측 결과</h2><p>현재 저장된 결과의 기술 통계입니다. 표의 n은 독립적인 화자/회의 수와 다를 수 있습니다. 유의성·불확실성은 하단 paired CI 표와 함께 해석해야 하며, 실행 완료가 성능 기준 통과를 뜻하지 않습니다.</p>',
          '<table><tr><th>실험</th><th>조건</th><th>n</th><th>지표</th><th>값</th><th>집계 기준</th></tr>']
    for r in tables['result_highlights']:
        row=dict(r,value=f"{r['value']:.2f}")
        body.append('<tr>'+''.join('<td>'+html.escape(str(row[k]))+'</td>' for k in ['experiment','condition','n','metric','value','aggregation'])+'</tr>')
    body.append('</table><h2>실험 누락 점검표</h2><table><tr><th>ID</th><th>요구 사항</th><th>상태</th><th>남은 조건/해석 제한</th></tr>')
    for r in coverage:body.append('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ['id','description','status','remaining'])+'</tr>')
    body.append('</table><h2>데이터 표</h2><ul>')
    for name,rows in tables.items():
        if rows:body.append(f'<li><a href="{name}.csv">{name}.csv</a>: {len(rows)} rows</li>')
    body.append('</ul>')
    for p in sorted((out/'figures').glob('*.png')):body.append(f'<img src="figures/{p.name}" alt="{p.stem}">')
    (out/'index.html').write_text('\n'.join(body))
    print(json.dumps({k:len(v) for k,v in tables.items()}),flush=True)

def figures(out,tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'figures';folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/f'{name}.png',dpi=160);fig.savefig(folder/f'{name}.pdf');plt.close(fig)
    rows=tables.get('realman_localization',[])
    if rows:
        groups=defaultdict(list)
        for r in rows:
            if r['mae'] is not None:groups[(r['condition'],r['state'])].append(r['mae'])
        names=sorted({k[0] for k in groups});fig,ax=plt.subplots(figsize=(11,4));positions=np.arange(len(names))
        for state,offset in [('static',-.2),('moving',.2)]:
            ax.bar(positions+offset,[np.mean(groups[(name,state)]) if (name,state) in groups else np.nan for name in names],width=.4,label=state)
        ax.set_xticks(positions,names,rotation=15);ax.set(ylabel='Mean clip azimuth MAE (degrees)',title='RealMAN single-source tracking; four declared rooms; active frames');ax.legend()
        save(fig,'supplement_realman_localization')
    rows=tables['libricss_official_summary']
    if rows:
        fig,ax=plt.subplots(figsize=(8,4));conditions=['0S','0L','OV10','OV20','OV30','OV40']
        split='test' if any(r['split']=='test' for r in rows) else 'dev'
        for method in ['raw_mono','css_mono','css_mc_mvdr']:
            vals={r['condition']:100*r['wer'] for r in rows if r['method']==method and r['split']==split}
            ax.plot(conditions,[vals.get(c,np.nan) for c in conditions],marker='o',label=method)
        ax.set(ylabel='Official SCTK WER (%)',title=f'LibriCSS {split}; completed segments only');ax.legend();save(fig,'fig1_libricss_overlap')
    rows=tables['text_correction']
    if rows:
        groups=defaultdict(list)
        for r in rows:
            if r['wder_after'] is not None:groups[(r['context'],r['confidence'])].append(r['wder_after'])
        contexts=sorted({k[0] for k in groups});positions=np.arange(len(contexts));fig,ax=plt.subplots(figsize=(10,4))
        for confidence,offset in [(False,-.2),(True,.2)]:
            ax.bar(positions+offset,[np.mean(groups[(c,confidence)]) if (c,confidence) in groups else np.nan for c in contexts],width=.4,label=f'confidence={confidence}')
        ax.set_xticks(positions,contexts,rotation=20);ax.set(ylabel='Matched-word speaker error',title='C1 context controls');ax.legend();save(fig,'fig4_context')
    rows=tables['clean_identity']
    if rows:
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,key,title in zip(axes,['N','imposed_overlap','duration'],['Enrollment inventory N','Imposed overlap support','Query duration (s)']):
            groups=defaultdict(list)
            for r in rows:
                if r['eer'] is not None:groups[(r['K'],r[key])].append(r['eer'])
            for k in [1,2,3]:
                values=sorted((x,np.mean(v)) for (kk,x),v in groups.items() if kk==k)
                if values:ax.plot([x for x,y in values],[y for x,y in values],marker='o',label=f'K={k}')
            ax.set(xlabel=title,ylabel='Mean cell EER');ax.legend()
        fig.suptitle('A1 controlled clean-source identity; remaining grid factors equally averaged');save(fig,'fig1_identity_grid')
    rows=tables['fusion']
    if rows:
        groups=defaultdict(list)
        for r in rows:groups[r['condition']].append(r)
        names=['None','A','S','L','A+S','A+L','S+L','A+S+L'];names=[n for n in names if n in groups]
        fig,ax=plt.subplots(figsize=(9,4));ax.bar(names,[np.mean([float(r['cpwer']) for r in groups[n]]) for n in names]);ax.set(ylabel='cpWER',title='Common-window factorial comparison');save(fig,'fig5_factorial')
        fig,ax=plt.subplots(figsize=(7,5))
        for n in names:
            good=[r for r in groups[n] if r['conditional_recovery'] is not None]
            if not good:continue
            x=np.mean([r['seconds'] for r in good]);y=np.mean([r['conditional_recovery'] for r in good])
            d=np.mean([r['damage_rate'] for r in good if r['damage_rate'] is not None]) if any(r['damage_rate'] is not None for r in good) else 0
            ax.scatter(x,y,s=40+500*d);ax.annotate(n,(x,y))
        ax.set(xlabel='Pipeline seconds per 20-second clip',ylabel='Conditional recovery',title='Recovery / compute; marker area reflects damage');save(fig,'fig6_tradeoff')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);run(p.parse_args())
