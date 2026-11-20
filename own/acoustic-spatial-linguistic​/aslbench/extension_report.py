"""Strict coverage audit, clustered statistics and publication figures for extension.

Only consumes saved results. No inference, audio devices, or result-dependent
selection of new experimental conditions is performed here.
"""
import argparse
import csv
import html
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from .common import dump,sha,safe_id

FACTORIAL=['None','A','S','L','A+S','A+L','S+L','A+S+L']
AUDIO=['T0_text_only','T1_raw_mono','T2_raw_plus_ASR','T3_beamformed_mono','T4_separated_tracks','misleading_hint','oracle_transcript']
DISPLAY={'none':'문맥 없음','current':'현재 발화','neighbors2':'앞뒤 2발화','neighbors5':'앞뒤 5발화','shuffled':'순서 교란','unrelated':'무관한 문맥','oracle':'정답 문맥','correct':'정상 문맥',
         'before':'교정 전','unconditional':'모든 교정 적용','gated':'신뢰도 기준 적용',
         'speakerbeam':'SpeakerBeam','blind_css_enrollment_selection':'분리 후 등록 음색 선택',
         'T0_text_only':'T0: 전사 → 텍스트 LM','T1_raw_mono':'T1: 원음 → ALM','T2_raw_plus_ASR':'T2: 원음 + ASR','T3_beamformed_mono':'T3: 빔포밍 음성','T4_separated_tracks':'T4: 분리 스트림','misleading_hint':'잘못된 힌트','oracle_transcript':'정답 전사 → 텍스트 LM',
         'mvdr_duplicate_mono16':'단일 채널 16회 복제 + MVDR','mvdr_phase_perturbed16':'위상 무작위화 + MVDR','mvdr_reference_phase16':'기준 채널 위상 + MVDR'}
DISPLAY.update({f'{kind}_{m}ch':f'{m}채널 평균 마스크'+(' + MVDR' if kind=='mvdr' else '') for m in [2,4,8,16] for kind in ['mask','mvdr']})
DISPLAY.update(official_plain='일반 전사 요청',single_text_json='단일 text JSON',primary_strict_turn_schema='기존 화자별 JSON')
DISPLAY.update(no_error='오류 없음',missing_utterance='발화 누락',swapped_speaker='화자 교환',merged_speakers='화자 병합',fragmented_speaker='화자 분절',asr_errors='음성 인식 오류',false_insertion='허위 삽입')
def display(value):return DISPLAY.get(value,value)

def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def mean(v):
    v=[float(x) for x in v if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def ratio(a,b):return a/b if b else None
def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def grouped(rows,keys):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k] for k in keys)].append(r)
    return g
def ci(values,clusters):
    groups=defaultdict(list)
    for v,c in zip(values,clusters):
        if v is not None and np.isfinite(v):groups[str(c)].append(float(v))
    sample=np.array([np.mean(groups[k]) for k in sorted(groups)])
    if not len(sample):return dict(mean=None,low=None,high=None,clusters=0)
    draws=np.random.default_rng(20261116).choice(sample,(2000,len(sample)),replace=True).mean(1)
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(mean=float(sample.mean()),low=float(lo),high=float(hi),clusters=len(sample))
def paired(rows,left,right,metric='cpwer',cluster='meeting'):
    groups=grouped(rows,['case']);values=[];clusters=[]
    for key in sorted(groups):
        by={r['condition']:r for r in groups[key]}
        if left in by and right in by and by[left].get(metric) is not None and by[right].get(metric) is not None:
            values.append(by[right][metric]-by[left][metric]);clusters.append(by[left][cluster])
    return dict(left=left,right=right,metric=metric,paired_cases=len(values),**ci(values,clusters))

def development_planning(root):
    """Precision planning from development results only; never attained power."""
    from scipy.stats import norm
    groups=defaultdict(lambda:defaultdict(list));prior=root.parent/'recovery_20261116'
    for p in sorted((prior/'fusion').glob('*/result.json')):
        r=read(p);groups['D: A+S+L minus A+S'][r['meeting']].append(r['conditions']['A+S+L']['cpwer']['error_rate']-r['conditions']['A+S']['cpwer']['error_rate'])
    for p in sorted((root.parent/'completion_20261116/tse_amplitude_correction').glob('*/result.json')):
        r=read(p)
        if not r['target_present']:continue
        a=r['metrics']['speakerbeam'];b=r['metrics']['blind_css_enrollment_selection']
        groups['A3: SpeakerBeam minus blind selection'][str(r['repeat'])].append(a['normalized_target_wer']['wer']-b['normalized_target_wer']['wer'])
    rows=[];z=norm.ppf(.975)+norm.ppf(.8)
    for study,g in groups.items():
        values=np.array([np.mean(g[k]) for k in sorted(g)]);sd=float(np.std(values,ddof=1));planned=129 if study.startswith('D:') else 5
        for effect in [.02,.05,.10]:rows.append(dict(study=study,pilot_clusters=len(values),pilot_cluster_sd=sd,effect_size=effect,normal_approx_required_clusters=max(2,int(np.ceil((z*sd/effect)**2))),planned_test_clusters=planned,normal_approx_minimum_detectable_difference=z*sd/np.sqrt(planned)))
    dump(root/'development_precision_plan.json',dict(rows=rows,only_development_results=True,selection='All released test meetings and the predeclared minimum five synthetic pairings; no stopping based on test significance',limits='Normal approximation from a small pilot; source identities may recur across pairings; not an achieved-power claim',timestamp=datetime.now().astimezone().isoformat()))
    return rows

def audit(root):
    protocol=read(root/'protocol.json');selection=protocol['selection'];frozen=read(root/'frozen_test_cases.json')
    caseids={r['id'] for r in frozen['cases']};testids={r['id'] for r in selection['test']};checks=[]
    def check(name,ok,detail):checks.append(dict(name=name,passed=bool(ok),detail=detail))
    check('frozen_scope',len(caseids)==516 and len(testids)==129,dict(cases=len(caseids),meetings=len(testids)))
    dev={r['meeting'] for r in selection['dev']};test={r['meeting'] for r in selection['test']}
    check('meeting_disjoint',not(dev&test),dict(dev=len(dev),test=len(test),intersection=sorted(dev&test)))
    check('no_device_actions',all(protocol.get(k) is True for k in ['no_audio_playback','no_audio_capture','no_mixer_access']), 'File inputs only')
    c1=[read(p) for p in sorted((root/'text_test/C1_metrics').glob('*/*.json'))]
    check('C1_grid',len(c1)==1806 and all(len(v)==14 for v in grouped(c1,['session']).values()) and {r['session'] for r in c1}==testids,dict(conditions=len(c1),meetings=len({r['session'] for r in c1})))
    from .language_experiment import utterances,CONTEXTS
    expected_responses=0;missing_responses=[]
    for sid in sorted(testids):
        hyp=read(root.parent/'recovery_20261116/notsofar_test'/safe_id(sid)/'hypotheses.json');units=utterances(hyp['words']['unknown'])
        indices=np.unique(np.linspace(0,len(units)-1,min(12,len(units)),dtype=int));expected_responses+=len(indices)*14
        for context in CONTEXTS:
            for confidence in [False,True]:
                for index in indices:
                    if not (root/'text_test/C1'/safe_id(sid)/context/str(confidence)/(str(index)+'.json')).is_file():missing_responses.append([sid,context,confidence,int(index)])
    observed_responses=len(list((root/'text_test/C1').glob('*/*/*/*.json')))
    check('C1_raw_responses',not missing_responses and observed_responses==expected_responses,dict(expected=expected_responses,actual=observed_responses,missing=missing_responses[:10]))
    c2=list((root/'text_test/C2').glob('*.json'));check('C2_injected',len(c2)==140,dict(conditions=len(c2)))
    for directory,names in [('audio_test',AUDIO),('real_errors_test',['none','correct','shuffled','unrelated'])]:
        observed={p.name for p in (root/directory).iterdir() if p.is_dir()};missing=[str(root/directory/c/(n+'.json')) for c in caseids for n in names if not (root/directory/c/(n+'.json')).is_file()]
        check(directory,observed==caseids and not missing,dict(expected=len(caseids)*len(names),case_count=len(observed),missing=missing[:10]))
    for directory,names in [('fusion_test',FACTORIAL),('common_backbone/evaluation',[n+'_'+k for n in FACTORIAL for k in ['known','unknown']])]:
        paths=sorted((root/directory).glob('*/result.json'));wrong=[p.parent.name for p in paths if set(read(p)['conditions'])!=set(names)]
        check(directory,{p.parent.name for p in paths}==caseids and not wrong,dict(cases=len(paths),conditions=len(paths)*len(names),wrong=wrong[:10]))
    identity=records(root/'clean_test_identity/trials.jsonl');unknown=list((root/'clean_test_identity/unknown').glob('*.json'))
    check('A1_test',len(identity)==23125 and len({r['trial_id'] for r in identity})==23125 and len(unknown)==625,dict(trials=len(identity),unknown=len(unknown)))
    tse=records(root/'target_extraction_test/trials.jsonl');present=sum(r['target_present'] for r in tse)
    check('A3_test',len(tse)==400 and len({r['id'] for r in tse})==400 and present==200 and all(m.get('normalized_asr_input') for r in tse for m in r['metrics'].values()),dict(cases=len(tse),present=present,absent=len(tse)-present))
    thresholds=read(root/'heldout_calibration/completion.json')
    check('frozen_thresholds',thresholds['thresholds_sha256']==sha(root/'frozen_calibration.json') and not thresholds['overlap'] and thresholds['identity_conditions']==50 and thresholds['target_presence_methods']==2,thresholds)
    neural=read(root/'neural_channels/completion.json');paths=list((root/'neural_channels').glob('*/result.json'))
    check('neural_channel_grid',neural['conditions']==2200 and len(paths)==200 and all(len(read(p)['conditions'])==11 for p in paths),neural)
    common=read(root/'common_backbone/protocol.json');complete=read(root/'common_backbone/completion.json');decision=read(root/'common_backbone/frozen_decision.json')
    train=set(common['training_meetings']);cal=set(common['calibration_meetings'])
    check('common_model_split',len(train)==24 and len(cal)==12 and not(train&cal or train&test or cal&test),dict(train=sorted(train),calibration=sorted(cal),test=len(test)))
    check('common_model_frozen',complete['shared_model_sha256']==decision['model_sha256']==sha(root/'common_backbone/shared_model.pt') and decision['test_metrics_used_for_selection'] is False,decision)
    confidence=read(root/'speaker_confidence/completion.json');check('confidence_test',confidence['test_meetings']==129 and confidence['model_sha256']==sha(root/'speaker_confidence/frozen_model.json'),confidence)
    fmt=read(root/'audio_format_diagnostic/completion.json');fmt_frozen=read(root/'audio_format_extension_protocol.json')
    fmt_cases={p.name for p in (root/'audio_format_diagnostic').iterdir() if p.is_dir()}
    check('heldout_audio_format',fmt['completed']==258 and fmt['frozen_selection_sha256']==sha(root/'audio_format_extension_protocol.json') and fmt_cases==set(fmt_frozen['case_ids']) and all((root/'audio_format_diagnostic'/case/(condition+'.json')).exists() for case in fmt_cases for condition in ['official_plain','single_text_json']),fmt)
    state=read(root/'state.json');required=[j for j in read(root.parent.parent/'configs/extension_queue.json')['jobs'] if j['module']!='aslbench.extension_report']
    incomplete={j['id']:state.get(j['id'],{}).get('status','missing') for j in required if state.get(j['id'],{}).get('status')!='completed'}
    check('queue_inference_completed',not incomplete,incomplete)
    report=dict(passed=all(r['passed'] for r in checks),checks=checks,scope='Software supplement, not physical or human-reference completion')
    dump(root/'report/execution_audit.json',report)
    if not report['passed']:raise RuntimeError('Incomplete extension: '+', '.join(r['name'] for r in checks if not r['passed']))
    return report

def collect(root,out):
    data={};summaries={};contrasts=[]
    def save(name,rows):data[name]=rows;csvwrite(out/(name+'.csv'),rows)
    if (root/'development_precision_plan.json').exists():
        planning=read(root/'development_precision_plan.json')['rows'];save('development_precision_plan',planning);summaries['planning']=planning
    c1=[]
    for p in sorted((root/'text_test/C1_metrics').glob('*/*.json')):
        r=read(p);c1.append({k:r[k] for k in ['session','meeting','context','confidence','matched_words','hypothesis_words','matching_coverage','wder_before','wder_after','changed_matched_words','corrected_words','damaged_words','correction_precision','damage_rate','abstentions','seconds','word_interval_confusion_before','word_interval_confusion_after']}|dict(cpwer=r['cpwer']['error_rate'],tcpwer=r['tcpwer']['error_rate'],word_interval_der=r['word_interval_der_after']))
    save('C1_test',c1);rows=[]
    for (context,confidence),rr in grouped(c1,['context','confidence']).items():
        delta=ci([r['wder_after']-r['wder_before'] for r in rr],[r['meeting'] for r in rr])
        rows.append(dict(context=context,confidence=confidence,n=len(rr),wder_before=mean(r['wder_before'] for r in rr),wder_after=mean(r['wder_after'] for r in rr),cpwer=mean(r['cpwer'] for r in rr),coverage=mean(r['matching_coverage'] for r in rr),repaired=sum(r['corrected_words'] for r in rr),damaged=sum(r['damaged_words'] for r in rr),delta=delta['mean'],delta_low=delta['low'],delta_high=delta['high']))
        rows[-1].update(correction_precision=ratio(sum(r['corrected_words'] for r in rr),sum(r['changed_matched_words'] for r in rr)),damage=ratio(sum(r['damaged_words'] for r in rr),sum(round(r['matched_words']*(1-r['wder_before'])) for r in rr if r['wder_before'] is not None)),confusion_before=mean(r['word_interval_confusion_before'] for r in rr),confusion_after=mean(r['word_interval_confusion_after'] for r in rr))
    summaries['C1']=rows;save('C1_summary',rows)
    injected=[]
    for p in sorted((root/'text_test/C2').glob('*.json')):
        r=read(p);injected.append({k:r.get(k) for k in ['repeat','session','injected_error','context','detection_type_correct','valid_detection_response','negative_control_false_positive','localized_detection','proposed_speaker_correct']}|dict(proposed_content_wer=r['proposed_content_wer']['wer'] if r.get('proposed_content_wer') else None))
    save('C2_injected',injected);rows=[]
    for (kind,context),rr in grouped(injected,['injected_error','context']).items():
        rows.append(dict(kind=kind,context=context,n=len(rr),valid=mean(r['valid_detection_response'] for r in rr),type_correct=mean(r['detection_type_correct'] for r in rr),localized=mean(r['localized_detection'] for r in rr),speaker_correct=mean(r['proposed_speaker_correct'] for r in rr),negative_false_positive=mean(r['negative_control_false_positive'] for r in rr),type_correct_all=sum(r['detection_type_correct'] is True for r in rr)/len(rr),localized_all=sum(r['localized_detection'] is True for r in rr)/len(rr),speaker_proposals=sum(r['proposed_speaker_correct'] is not None for r in rr),correct_speaker_proposals=sum(r['proposed_speaker_correct'] is True for r in rr),content_proposals=sum(r['proposed_content_wer'] is not None for r in rr),content_wer=mean(r['proposed_content_wer'] for r in rr)))
    summaries['C2_injected']=rows;save('C2_injected_summary',rows)
    audio=[]
    for p in sorted((root/'audio_test').glob('*/*.json')):
        if p.stem not in AUDIO:continue
        r=read(p);m=r['metrics'];audio.append(dict(case=r['case']['id'],meeting=r['case']['id'].split('_mc_')[0],condition=r['condition'],wer=m['wer'],cpwer=m['cpwer']['error_rate'],schema_valid=m['valid_output_schema'],strict_json=m['strict_json'],overlap_recall=m['overlapped_word_recall'],overlap_words=m['overlapped_word_reference_count'],derived_speaker_count_exact=m['derived_speaker_count_exact'],unsupported_insertion_proxy=m['unsupported_insertion_proxy'],lexical_unsupported=m['lexical_unsupported_insertions'],seconds=r.get('seconds',r.get('response',{}).get('seconds')),gpu_joules=r.get('gpu_energy_joules',r.get('response',{}).get('gpu_energy_joules')),misleading_token_copied=r.get('misleading_token_copied'),peak_torch_bytes=r.get('peak_torch_allocated_bytes',r.get('response',{}).get('peak_torch_allocated_bytes'))))
    save('C3_test',audio);rows=[]
    for name in AUDIO:
        rr=[r for r in audio if r['condition']==name];value=ci([r['cpwer'] for r in rr],[r['meeting'] for r in rr])
        rows.append(dict(condition=name,n=len(rr),cpwer=value['mean'],low=value['low'],high=value['high'],wer=mean(r['wer'] for r in rr),valid_schema=mean(r['schema_valid'] for r in rr),strict_json=mean(r['strict_json'] for r in rr),overlap_recall=ratio(sum((r['overlap_recall'] or 0)*r['overlap_words'] for r in rr),sum(r['overlap_words'] for r in rr)),speaker_count_accuracy=mean(r['derived_speaker_count_exact'] for r in rr),unsupported_insertion_proxy=mean(r['unsupported_insertion_proxy'] for r in rr),seconds=mean(r['seconds'] for r in rr),gpu_joules=mean(r['gpu_joules'] for r in rr),peak_torch_mib=mean(r['peak_torch_bytes']/2**20 if r['peak_torch_bytes'] is not None else None for r in rr),misleading_copy_rate=mean(r['misleading_token_copied'] for r in rr)))
    summaries['C3']=rows;save('C3_summary',rows)
    for left,right in [('T1_raw_mono','T2_raw_plus_ASR'),('T1_raw_mono','T3_beamformed_mono'),('T1_raw_mono','T4_separated_tracks'),('T1_raw_mono','misleading_hint')]:contrasts.append(dict(study='C3',**paired(audio,left,right)))
    formats=[]
    for r in csv.DictReader((root/'audio_format_diagnostic/lexical_metrics.csv').open()):
        name=r['condition'];case=r['case'];folder=case.removeprefix('notsofar_');words=int(r['reference_words'])
        if name=='primary_strict_turn_schema':
            source=read(root/'audio_test'/folder/'T1_raw_mono.json');valid=source['metrics']['valid_output_schema'];seconds=source['seconds']
        else:
            source=read(root/'audio_format_diagnostic'/case/(name+'.json'));valid=source['expected_text_schema_valid'];seconds=source['response']['seconds']
        formats.append(dict(case=case,meeting=folder.split('_mc_')[0],condition=name,reference_words=words,lexical_recall=float(r['lexical_word_recall']),extra_words=int(r['lexical_extra_words']),extra_per_reference=ratio(int(r['lexical_extra_words']),words),expected_schema_valid=valid,seconds=seconds))
    save('C3_format_test',formats);rows=[]
    for name in ['primary_strict_turn_schema','official_plain','single_text_json']:
        rr=[r for r in formats if r['condition']==name];v=ci([r['lexical_recall'] for r in rr],[r['meeting'] for r in rr])
        rows.append(dict(condition=name,n=len(rr),lexical_recall=v['mean'],low=v['low'],high=v['high'],extra_per_reference=mean(r['extra_per_reference'] for r in rr),extra_words=sum(r['extra_words'] for r in rr),valid_schema=mean(r['expected_schema_valid'] for r in rr),seconds=mean(r['seconds'] for r in rr)))
    summaries['C3_format']=rows;save('C3_format_summary',rows)
    for name in ['official_plain','single_text_json']:contrasts.append(dict(study='C3_format',**paired(formats,'primary_strict_turn_schema',name,'lexical_recall')))
    for directory,key,known in [('fusion_test','D',False),('common_backbone/evaluation','common',True)]:
        flat=[];speaker_rows=[]
        for p in sorted((root/directory).glob('*/result.json')):
            r=read(p)
            for name,m in r['conditions'].items():
                flat.append(dict(case=r['case'],meeting=r['meeting'],condition=name,cpwer=m['cpwer']['error_rate'],tcpwer=m['tcpwer']['error_rate'],word_interval_der=m.get('word_interval_diarization',m.get('diarization_on_word_intervals',{})).get('der'),worst_speaker_wer=m.get('worst_speaker_wer'),worst_quintile=m.get('worst_performance_quintile_mean_wer'),recovery=m.get('conditional_recovery'),missing_recovery=m.get('missing_utterance_recovery_recall'),baseline_missing=m.get('baseline_content_missing_utterances'),damage=m.get('damage_rate'),seconds=m.get('seconds')))
                speaker_rows.extend(dict(meeting=r['meeting'],condition=name,**v) for v in m.get('per_speaker_cpwer',[]))
        save(key+'_test',flat);rows=[]
        for name in [n+'_'+k for k in ['unknown','known'] for n in FACTORIAL] if known else FACTORIAL:
            rr=[r for r in flat if r['condition']==name];v=ci([r['cpwer'] for r in rr],[r['meeting'] for r in rr])
            rows.append(dict(condition=name,n=len(rr),cpwer=v['mean'],low=v['low'],high=v['high'],clusters=v['clusters'],tcpwer=mean(r['tcpwer'] for r in rr),der=mean(r['word_interval_der'] for r in rr),worst_speaker_wer=mean(r['worst_speaker_wer'] for r in rr),worst_eligible=sum(r['worst_speaker_wer'] is not None for r in rr),recovery=mean(r['recovery'] for r in rr),damage=mean(r['damage'] for r in rr),seconds=mean(r['seconds'] for r in rr)))
            rows[-1].update(missing_recovery=ratio(sum((r['missing_recovery'] or 0)*(r['baseline_missing'] or 0) for r in rr),sum(r['baseline_missing'] or 0 for r in rr)),baseline_missing=sum(r['baseline_missing'] or 0 for r in rr))
        save(key+'_summary',rows);summaries[key]=rows
        speaker_aggregate=[]
        for (meeting,condition,speaker),ss in grouped(speaker_rows,['meeting','condition','speaker']).items():
            words=sum(v['n_words'] for v in ss);errors=sum(v['errors'] for v in ss)
            speaker_aggregate.append(dict(meeting=meeting,condition=condition,speaker=speaker,words=words,errors=errors,wer=ratio(errors,words),eligible=words>=50))
        save(key+'_speaker_aggregate',speaker_aggregate);worst=[]
        for name in [r['condition'] for r in rows]:
            values=sorted((r['wer'] for r in speaker_aggregate if r['condition']==name and r['eligible']),reverse=True)
            worst.append(dict(condition=name,minimum_words=50,eligible_speaker_meeting_pairs=len(values),worst_wer=max(values) if values else None,worst_quintile_mean=mean(values[:max(1,int(np.ceil(len(values)*.2)))])))
        save(key+'_worst_speaker',worst);summaries[key+'_worst_speaker']=worst
        for suffix in ['_unknown','_known'] if known else ['']:
            for left,right in [('None','A'),('None','S'),('None','L'),('A','A+S'),('S','A+S'),('A+S','A+S+L')]:contrasts.append(dict(study=key,**paired(flat,left+suffix,right+suffix)))
    overlap=[];oracle=[];language_generation=[]
    for p in sorted((root/'fusion_test').glob('*/result.json')):
        r=read(p);oracle.append(dict(case=r['case'],meeting=r['meeting'],oracle_successes=r['oracle_selective_successes'],reference_utterances=r['n_reference_utterances']))
        base=read(p.parent/'base.json')
        for name,source in [('L','None'),('A+L','A'),('S+L','S'),('A+S+L','A+S')]:
            corrected=read(p.parent/(name+'.json'));response=corrected['response'];parsed=response['parsed'];before=base['words'][source];after=corrected['words']
            if len(before)!=len(after) or any(any(a[k]!=b[k] for k in ['word','start','end']) for a,b in zip(before,after)):raise ValueError('D language correction changed transcript or time boundaries')
            language_generation.append(dict(case=r['case'],meeting=r['meeting'],condition=name,strict_json=response['strict_json'],parsed_object=isinstance(parsed,dict),abstained=isinstance(parsed,dict) and parsed.get('abstain') is True,nonabstaining=isinstance(parsed,dict) and parsed.get('abstain') is False,output_tokens=response['output_tokens'],output_limit_reached=response['output_tokens']>=512,changed_words=sum(a['speaker']!=b['speaker'] for a,b in zip(before,after)),words=len(before),generation_seconds=response['seconds']))
        for pair in r['pairwise_recovery']:overlap.append(dict(case=r['case'],meeting=r['meeting'],baseline=pair['baseline'],alternative=pair['alternative'],baseline_errors=len(pair['baseline_errors']),alternative_errors=len(pair['alternative_errors']),shared_errors=len(pair['shared_errors']),jaccard=pair['error_jaccard'],recovery=pair['conditional_recovery'],damage=pair['damage_rate']))
    save('D_error_intersections',overlap);save('D_oracle_selection',oracle);summaries['D_oracle']=dict(successes=sum(r['oracle_successes'] for r in oracle),reference_utterances=sum(r['reference_utterances'] for r in oracle));summaries['D_oracle']['success_rate']=ratio(summaries['D_oracle']['successes'],summaries['D_oracle']['reference_utterances'])
    save('D_language_generation',language_generation);rows=[]
    for (name,),rr in grouped(language_generation,['condition']).items():rows.append(dict(condition=name,n=len(rr),strict_json=mean(r['strict_json'] for r in rr),parsed_object=mean(r['parsed_object'] for r in rr),abstained=mean(r['abstained'] for r in rr),nonabstaining=mean(r['nonabstaining'] for r in rr),output_limit_reached=mean(r['output_limit_reached'] for r in rr),changed_words=sum(r['changed_words'] for r in rr),changed_case_rate=mean(r['changed_words']>0 for r in rr),output_tokens=mean(r['output_tokens'] for r in rr),generation_seconds=mean(r['generation_seconds'] for r in rr)))
    summaries['D_language_generation']=rows;save('D_language_generation_summary',rows)
    real=[];real_details=[]
    for p in sorted((root/'real_errors_test').glob('*/*.json')):
        r=read(p)
        if 'localized_true_positives' not in r:continue
        real.append({k:r.get(k) for k in ['case','meeting','context','valid_response','scored_issue_count','localized_true_positives','false_positives','reference_events','negative_control_false_positive','action']}|dict(unadjudicated_issues=len(r.get('unadjudicated_issues',[]))))
        for i,d in enumerate(r.get('details',[])):
            real_details.append(dict(case=r['case'],meeting=r['meeting'],context=r['context'],proposal=i,matched=d['matched_reference_event'] is not None,speaker_correct=d.get('proposed_speaker_correct'),content_wer=d['proposed_content_wer']['wer'] if d.get('proposed_content_wer') else None,**{'verified_'+name:d.get('independent_acoustic_reverification_success',{}).get(name) for name in ['S','A+S','A+S+L']}))
    save('C2_actual_proposal_details',real_details)
    save('C2_actual',real);rows=[]
    for (context,),rr in grouped(real,['context']).items():
        tp=sum(r['localized_true_positives'] for r in rr);n=sum(r['scored_issue_count'] for r in rr);events=sum(r['reference_events'] for r in rr)
        rows.append(dict(context=context,n=len(rr),valid=mean(r['valid_response'] for r in rr),true_positives=tp,proposals=n,reference_events=events,precision=ratio(tp,n),recall=ratio(tp,events),negative_cases=sum(r['negative_control_false_positive'] is not None for r in rr),negative_false_positive_rate=mean(r['negative_control_false_positive'] for r in rr)))
        dd=[d for d in real_details if d['context']==context and d['matched']]
        rows[-1].update(matched_proposals=len(dd),speaker_proposals=sum(d['speaker_correct'] is not None for d in dd),speaker_correct=sum(d['speaker_correct'] is True for d in dd),content_proposals=sum(d['content_wer'] is not None for d in dd),content_wer=mean(d['content_wer'] for d in dd),unadjudicated_issues=sum(r['unadjudicated_issues'] for r in rr),**{'verified_'+name:mean(d['verified_'+name] for d in dd) for name in ['S','A+S','A+S+L']},**{'action_'+action:sum(r['action']==action for r in rr) for action in ['abstain','acoustic_reverification','propose_correction']})
        rows[-1]['action_other']=len(rr)-sum(rows[-1]['action_'+a] for a in ['abstain','acoustic_reverification','propose_correction'])
    save('C2_actual_summary',rows);summaries['C2']=rows
    identity=read(root/'clean_test_identity/summary.json')['conditions'];save('A1_test_conditions',identity)
    identity_rows=[]
    for (n,k),rr in grouped(identity,['N','K']).items():
        weights=[r['n_trials'] for r in rr]
        identity_rows.append(dict(N=n,K=k,trials=sum(weights),top1_accuracy=float(np.average([r['top1_accuracy'] for r in rr],weights=weights)),margin=float(np.average([r['mean_margin'] for r in rr],weights=weights)),condition_mean_eer=float(np.average([r['eer'] for r in rr],weights=weights)),condition_mean_min_dcf=float(np.average([r['min_dcf'] for r in rr],weights=weights))))
    summaries['A1']=identity_rows;save('A1_summary',identity_rows)
    for name in ['identity_detection','target_presence_detection']:
        rows=read(root/'heldout_calibration'/(name+'.json'));save(name,rows);summaries[name]=rows
    tse=[]
    for r in records(root/'target_extraction_test/trials.jsonl'):
        for method,m in r['metrics'].items():
            tse.append({k:r[k] for k in ['id','repeat','K','SIR','target_present','enrollment_seconds']}|dict(case=r['id'],condition=method,wer=m['target_wer']['wer'] if m.get('target_wer') else None,si_sdri=m['si_sdri'],power_db=m['projected_output_input_power_db'],interference_cosine=m['interference_cosine'],stoi=(m['quality'] or {}).get('stoi'),pesq=(m['quality'] or {}).get('pesq')))
    save('A3_test',tse);rows=[]
    for (method,k,enroll,present),rr in grouped(tse,['condition','K','enrollment_seconds','target_present']).items():
        rows.append(dict(method=method,K=k,enrollment_seconds=enroll,target_present=present,n=len(rr),si_sdri_defined=sum(r['si_sdri'] is not None for r in rr),wer=mean(r['wer'] for r in rr),si_sdri=mean(r['si_sdri'] for r in rr),stoi=mean(r['stoi'] for r in rr),pesq=mean(r['pesq'] for r in rr),power_db=mean(r['power_db'] for r in rr),interference_cosine=mean(r['interference_cosine'] for r in rr)))
    save('A3_summary',rows);summaries['A3']=rows
    summaries['A3_leakage']=[dict(method=method,K=k,target_present=present,n=len(rr),power_db=mean(r['power_db'] for r in rr),interference_cosine=mean(r['interference_cosine'] for r in rr)) for (method,k,present),rr in grouped(tse,['condition','K','target_present']).items()];save('A3_leakage',summaries['A3_leakage'])
    for metric in ['wer','si_sdri']:contrasts.append(dict(study='A3_present',**paired([r for r in tse if r['target_present']], 'blind_css_enrollment_selection','speakerbeam',metric,'repeat')))
    neural=[];neural_resources=[]
    for p in sorted((root/'neural_channels').glob('*/result.json')):
        r=read(p)
        resource=r['encoder_gpu_cost'];neural_resources.append(dict(case=p.parent.name,encoder_seconds=r['mask_seconds'],gpu_joules=resource.get('gpu_energy_joules'),peak_torch_mib=resource['peak_torch_allocated_bytes']/2**20))
        for method,m in r['conditions'].items():
            neural.append({k:r['case'][k] for k in ['repeat','K','SIR','imposed_overlap']}|dict(case=p.parent.name,condition=method,wer=m['target_wer']['wer'],si_sdri=m['si_sdri'],stoi=m['quality'].get('stoi'),pesq=m['quality'].get('pesq'),leakage_db=m['projection_leakage_db'],seconds=m['seconds'],rtf=m['rtf']))
    save('neural_encoder_resources',neural_resources);summaries['neural_resources']=dict(cases=len(neural_resources),encoder_seconds=mean(r['encoder_seconds'] for r in neural_resources),gpu_joules=mean(r['gpu_joules'] for r in neural_resources),peak_torch_mib_mean=mean(r['peak_torch_mib'] for r in neural_resources),peak_torch_mib_max=max(r['peak_torch_mib'] for r in neural_resources))
    save('neural_channels',neural);rows=[]
    for (method,),rr in grouped(neural,['condition']).items():
        v=ci([r['wer'] for r in rr],[r['repeat'] for r in rr]);rows.append(dict(condition=method,n=len(rr),si_sdri_defined=sum(r['si_sdri'] is not None for r in rr),wer=v['mean'],low=v['low'],high=v['high'],si_sdri=mean(r['si_sdri'] for r in rr),stoi=mean(r['stoi'] for r in rr),pesq=mean(r['pesq'] for r in rr),leakage_db=mean(r['leakage_db'] for r in rr),seconds=mean(r['seconds'] for r in rr),rtf=mean(r['rtf'] for r in rr)))
    save('neural_summary',rows);summaries['neural']=rows
    rows=[]
    for (method,k,sir,overlap),rr in grouped(neural,['condition','K','SIR','imposed_overlap']).items():
        rows.append(dict(condition=method,K=k,SIR=sir,imposed_overlap=overlap,n=len(rr),wer=mean(r['wer'] for r in rr),si_sdri=mean(r['si_sdri'] for r in rr),stoi=mean(r['stoi'] for r in rr),pesq=mean(r['pesq'] for r in rr)))
    save('neural_subgroups',rows)
    for other in ['mvdr_2ch','mvdr_4ch','mvdr_8ch','mvdr_duplicate_mono16','mvdr_phase_perturbed16','mvdr_reference_phase16']:
        for metric in ['wer','si_sdri']:contrasts.append(dict(study='neural',**paired(neural,other,'mvdr_16ch',metric,'repeat')))
    confidence=[]
    for p in sorted((root/'speaker_confidence').glob('*/result.json')):
        r=read(p);confidence.append({k:r[k] for k in ['meeting','session','matched_words','matching_coverage','wder_before','wder_unconditional','wder_gated','baseline_correct','unconditional_damaged','gated_damaged','unconditional_repaired','gated_repaired','threshold']}|dict(cpwer_before=r['cpwer_before']['error_rate'],cpwer_unconditional=r['cpwer_unconditional']['error_rate'],cpwer_gated=r['cpwer_gated']['error_rate'],brier=r['reliability']['brier'],ece=r['reliability']['ece10'],changed_words_unconditional=r.get('changed_words_unconditional',0),changed_words_gated=r.get('changed_words_gated',0)))
    change_counts={name:sum(r['changed_words_'+name] for r in confidence) for name in ['unconditional','gated']}
    save('confidence_test',confidence);summaries['confidence']=[dict(condition=name,n=len(confidence),wder=mean(r['wder_'+name] for r in confidence),cpwer=mean(r['cpwer_'+name] for r in confidence),damage=ratio(sum(r[name+'_damaged'] for r in confidence),sum(r['baseline_correct'] for r in confidence)) if name!='before' else 0,changed_words=change_counts.get(name,0)) for name in ['before','unconditional','gated']]
    save('confidence_summary',summaries['confidence'])
    for name in ['unconditional','gated']:
        contrasts.append(dict(study='confidence',left='before',right=name,metric='wder',paired_cases=len(confidence),**ci([r['wder_'+name]-r['wder_before'] if r['wder_before'] is not None else None for r in confidence],[r['meeting'] for r in confidence])))
    dump(out/'summaries.json',summaries);dump(out/'paired_contrasts.json',contrasts);save('paired_contrasts',contrasts)
    return data,summaries,contrasts

def figures(root,out,data,s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    entries=[]
    def save(name,fig,title,caption):
        fig.tight_layout();fig.savefig(out/(name+'.svg'),bbox_inches='tight');fig.savefig(out/(name+'.png'),bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
        entries.append(dict(id=name,title=title,caption=caption))
    fig,ax=plt.subplots(figsize=(9,4));rows=s['C1'];labels=[display(r['context'])+(' +신뢰도' if r['confidence'] else '') for r in rows];x=np.arange(len(rows))
    ax.errorbar(x,[100*r['delta'] for r in rows],yerr=[[100*(r['delta']-r['delta_low']) for r in rows],[100*(r['delta_high']-r['delta']) for r in rows]],fmt='o',capsize=3);ax.axhline(0,color='gray',lw=1);ax.set_xticks(x,labels,rotation=65,ha='right');ax.set_ylabel('교정 후 − 교정 전 WDER (퍼센트포인트)')
    save('c1_context_test',fig,'문맥 교정의 독립 회의 평가','129개 회의 평균과 회의 단위 부트스트랩 95% 신뢰구간. 0보다 작으면 개선이다. WDER는 정답 단어와 대응된 인식 단어에 한정한다.')
    fig,axes=plt.subplots(1,2,figsize=(10,4));rows=s['C3'];labels=[display(r['condition']).replace(': ',':\n').replace(' → ','\n→ ') for r in rows]
    axes[0].bar(np.arange(len(rows)),[100*r['cpwer'] for r in rows]);axes[0].set_ylabel('cpWER (%)');axes[1].bar(np.arange(len(rows)),[100*r['valid_schema'] for r in rows],color='#428f88');axes[1].set_ylabel('화자별 출력 형식 준수율 (%)');axes[1].set_ylim(0,105)
    for ax in axes:ax.set_xticks(range(len(rows)),labels,rotation=65,ha='right')
    save('c3_quality_format',fig,'오디오 언어 모델: 오류율과 출력 형식','129개 회의의 516개 고정 구간. 형식 위반 응답도 원문을 가설 전사로 남겨 채점했다. oracle_transcript는 정답 전사를 입력한 별도 참조 조건이다.')
    fig,axes=plt.subplots(1,2,figsize=(9,4));rows=s['C3_format'];x=np.arange(len(rows));y=np.array([r['lexical_recall']*100 for r in rows])
    axes[0].bar(x,y,color='#337b95');axes[0].errorbar(x,y,yerr=[y-np.array([r['low']*100 for r in rows]),np.array([r['high']*100 for r in rows])-y],fmt='none',ecolor='black',capsize=3);axes[0].set_ylabel('단어 다중집합 Recall (%)')
    axes[1].bar(x,[100*r['extra_per_reference'] for r in rows],color='#b57d55');axes[1].set_ylabel('참조에 대응되지 않은 출력 단어 / 참조 단어 (%)')
    for ax in axes:ax.set_xticks(x,[display(r['condition']) for r in rows],rotation=20,ha='right')
    save('c3_format_generalization',fig,'개발 단계에서 정한 출력 형식의 별도 평가','평가 회의 129개에서 첫 고정 구간 하나씩 사용했다. 일반 전사와 단일 text JSON 요청은 개발 실험의 요청문 그대로다. 이 지표는 단어 순서·화자 할당을 평가하지 않으므로 정식 화자별 인식 점수나 청취 검증을 대신하지 않는다.')
    for key,name,title in [('D','d_test','여덟 정보 접근 조건: 기존 파이프라인'),('common','common_test','같은 학습 모델에서의 특징 제거')]:
        rows=[r for r in s[key] if key=='D' or r['condition'].endswith('_unknown')];fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(rows));y=np.array([r['cpwer']*100 for r in rows]);ax.bar(x,y,color='#337b95');ax.errorbar(x,y,yerr=[y-np.array([r['low']*100 for r in rows]),np.array([r['high']*100 for r in rows])-y],fmt='none',ecolor='black',capsize=3);ax.set_xticks(x,[r['condition'].replace('_unknown','') for r in rows]);ax.set_ylabel('cpWER (%)')
        save(name,fig,title,'516개 구간, 129개 회의 단위 부트스트랩 95% 신뢰구간. 같은 회의의 구간을 독립 표본으로 세지 않았다.'+(' 공통 모델에서는 화자 수를 모르는 조건을 표시한다. 전사와 시간은 모든 조건에서 동일하다.' if key=='common' else '방법별 구조·학습 자료가 달라 순수한 정보의 인과 효과로 해석하지 않는다.'))
    fig,axes=plt.subplots(1,2,figsize=(9,4));rows=s['identity_detection']
    for rule,style in [('development_eer_threshold','-o'),('development_far05_threshold','--s')]:
        rr=sorted([r for r in rows if r['N']==10 and r['rule']==rule],key=lambda r:r['duration'])
        for ax,key in zip(axes,['true_positive_rate','false_positive_rate']):ax.plot([r['duration'] for r in rr],[100*r[key] for r in rr],style,label='개발 EER 기준' if 'eer' in rule else '개발 오수락 5% 기준');ax.set_xlabel('질의 길이 (초)');ax.set_ylim(-3,103)
    axes[0].set_ylabel('등록 화자 수락률 (%)');axes[1].set_ylabel('미등록 화자 오수락률 (%)');axes[0].legend()
    save('heldout_identity',fig,'다른 화자에게 적용한 고정 식별 기준','등록 후보 10명. 개발용 화자 40명과 평가용 화자 40명의 ID가 겹치지 않는다. 기준은 평가 실행 전에 고정했다. 평가 오수락률이 개발 목표 5%와 같아야 하는 것은 아니다.')
    fig,axes=plt.subplots(1,2,figsize=(9,4));identity=data['A1_test_conditions'];durations=[.5,1,2,4,8]
    for k in [1,2,3]:
        rr=[r for r in identity if r['N']==10 and r['K']==k and (k==1 or (r['SIR']==0 and r['imposed_overlap']==.6))]
        for ax,key,scale in [(axes[0],'top1_accuracy',100),(axes[1],'mean_margin',1)]:ax.plot(durations,[scale*float(np.average([r[key] for r in rr if r['duration']==d],weights=[r['n_trials'] for r in rr if r['duration']==d])) for d in durations],'-o',label=f'K={k}');ax.set_xticks(durations);ax.set_xlabel('질의 음성 길이 (초)')
    axes[0].set_ylabel('등록 후보 중 1위 식별 정확도 (%)');axes[1].set_ylabel('목표·비목표 코사인 유사도 차이');axes[0].legend()
    save('identity_test_robustness',fig,'다른 화자 자료에서의 길이·동시 원음 수 민감도','등록 후보 10명, 길이별 25회 화자 조합. K=1은 단일 음성, K=2/3은 SIR 0 dB·설정 겹침 60% 조건이다. 나머지 SIR·겹침·후보 수·유사도 계층의 모든 조건도 계산하여 원표에 보존했다. 후보 수 N을 실제 세션 참여자 수와 동일시하지 않는다.')
    fig,axes=plt.subplots(1,2,figsize=(9,4));rows=s['neural'];by={r['condition']:r for r in rows}
    for kind,label in [('mask','평균 마스크'),('mvdr','평균 마스크 + MVDR')]:
        rr=[by[f'{kind}_{m}ch'] for m in [2,4,8,16]]
        for ax,key,scale in [(axes[0],'wer',100),(axes[1],'si_sdri',1)]:ax.plot([2,4,8,16],[scale*r[key] for r in rr],'-o',label=label);ax.set_xticks([2,4,8,16]);ax.set_xlabel('서로 다른 입력 채널 수')
    axes[0].set_ylabel('대상 WER (%)');axes[1].set_ylabel('SI-SDR 개선량 (dB)');axes[0].legend()
    save('neural_channels_curve',fig,'동일 신경망을 사용한 2·4·8·16채널 비교','동일한 원음·측정 전달응답으로 만든 200개 혼합. 각 마이크에 같은 단일 채널 신경망을 적용하고 추정 마스크를 정렬·평균한다. 미리 학습된 16채널 공간 신경망으로 간주하지 않는다.')
    fig,axes=plt.subplots(1,2,figsize=(10,4));names=['mvdr_16ch','mvdr_duplicate_mono16','mvdr_phase_perturbed16','mvdr_reference_phase16'];labels=['원래 16채널','단일 채널 복제','위상 무작위화','기준 채널 위상']
    for ax,key,scale in [(axes[0],'wer',100),(axes[1],'si_sdri',1)]:ax.bar(range(4),[by[n][key]*scale for n in names]);ax.set_xticks(range(4),labels,rotation=25,ha='right')
    axes[0].set_ylabel('대상 WER (%)');axes[1].set_ylabel('SI-SDR 개선량 (dB)')
    save('neural_phase_controls',fig,'공간 관측을 변경한 대조 실험','위상 대조군은 추정 마스크를 고정하고 빔포머 관측만 변경한다. 따라서 모든 공간 정보가 제거됐다는 의미가 아니다. 단일 채널 복제는 0번 채널의 마스크만 사용한다.')
    fig,axes=plt.subplots(1,2,figsize=(9,4));tse=[r for r in data['A3_test'] if r['target_present']]
    for method,label in [('speakerbeam','SpeakerBeam'),('blind_css_enrollment_selection','분리 후 등록 음색 선택')]:
        for ax,key,scale in [(axes[0],'wer',100),(axes[1],'si_sdri',1)]:ax.plot([2,3],[scale*mean(r[key] for r in tse if r['condition']==method and r['K']==k) for k in [2,3]],'-o',label=label);ax.set_xticks([2,3]);ax.set_xlabel('동시 원음 수 K')
    axes[0].set_ylabel('대상 WER (%)');axes[1].set_ylabel('SI-SDR 개선량 (dB)');axes[0].legend()
    save('target_extraction_test',fig,'독립 화자 자료의 대상 음성 추출','대상 존재 200조건, 부재 200조건을 분리했다. 그림은 존재 조건만 표시한다. 인식 입력은 혼합음 기준으로 최대 진폭을 맞추며 원본 추출 파형도 보존한다.')
    reliability=read(root/'speaker_confidence/reliability.json');fig,axes=plt.subplots(1,2,figsize=(9,4));bins=reliability['bins'];axes[0].plot([0,1],[0,1],':',color='gray');axes[0].plot([b['confidence'] for b in bins],[b['accuracy'] for b in bins],'-o');axes[0].set(xlabel='예측 화자 정답 확률',ylabel='관측 화자 정답 비율',xlim=(0,1),ylim=(0,1));rows=s['confidence'];axes[1].bar(range(3),[100*r['wder'] for r in rows]);axes[1].set_xticks(range(3),['교정 전','모든 교정 적용','신뢰도 기준 적용']);axes[1].set_ylabel('WDER (%)')
    save('confidence_calibration',fig,'화자 신뢰도 보정과 수정 수락 규칙','개발 회의 24개로 확률 모델을 학습하고 12개로 보정·수락 기준을 정했다. 그림은 평가 회의 129개의 결과다. 정답과 단어가 대응된 인식 단어만 신뢰도 평가에 포함한다. 응답 생성 후 수락 여부를 판정하므로 추론 비용 절감은 주장하지 않는다.')
    fig,axes=plt.subplots(1,2,figsize=(9,4));rows=s['D'];axes[0].scatter([100*r['damage'] for r in rows],[100*r['recovery'] for r in rows]);axes[1].scatter([r['seconds'] for r in rows],[100*r['cpwer'] for r in rows])
    for r in rows:axes[0].annotate(r['condition'],(100*r['damage'],100*r['recovery']),xytext=(4,4),textcoords='offset points');axes[1].annotate(r['condition'],(r['seconds'],100*r['cpwer']),xytext=(4,4),textcoords='offset points')
    axes[0].set(xlabel='기존 성공 발화 손상률 (%)',ylabel='기존 실패 발화 복구율 (%)');axes[1].set(xlabel='구간당 기록된 처리 시간 (초)',ylabel='cpWER (%)')
    save('recovery_damage_cost',fig,'복구·손상·처리 시간의 관계','복구·손상의 기준은 단일 채널 ASR와 익명 화자 하나를 사용하는 None 조건이다. 성공은 화자 대응, 발화 WER≤0.2, 시간 IoU≥0.5를 함께 요구한다. 처리 시간은 원 파이프라인의 기록된 비용 범위를 따른다. 모델 로딩·호스트 부하를 통제한 실시간 지연 보장은 아니다.')
    dump(out/'figures.json',entries);return entries

def render(root,out,s,contrasts,figs,audited):
    from .research_report import table,number
    esc=lambda x:html.escape(str(x));pct=lambda v:number(v*100 if v is not None else None)
    b=[];figby={r['id']:r for r in figs}
    def p(text):b.append('<p>'+text+'</p>')
    def heading(text):b.append('<h3 id="extension-'+text.split()[0].replace('.','-')+'">'+text+'</h3>')
    def figure(name):
        r=figby[name];svg=(out/(name+'.svg')).read_text();svg=svg[svg.index('<svg'):]
        b.append('<figure>'+svg+'<figcaption><strong>'+esc(r['title'])+'</strong><br>'+esc(r['caption'])+'</figcaption></figure>')
    p('<strong>이 절의 구성:</strong> '+' · '.join('<a href="#extension-14-'+str(i)+'">14.'+str(i)+' '+label+'</a>' for i,label in enumerate(['평가 자료','화자 식별과 고정 기준','대상 음성 추출','채널 수 비교','문맥 교정·신뢰도','오류 탐지·오디오 모델','정보 결합·공통 모델','불확실성','남은 범위·재현 자료'],1)))
    heading('14.1 추가 실행의 목적과 평가 자료')
    p('초기 실행에서 부족했던 부분은 현장 제약만이 아니었다. 언어 모델과 정보 결합 비교가 개발 자료 일부에 집중되어 있었고, 서로 다른 2·4·8·16개 관측 채널을 같은 신경망으로 비교한 결과와 공통 학습 모델의 특징 제거 비교가 없었다. 이번 추가 실행은 이 범위를 보완한다. 새 소리 재생·녹음·믹서 설정 변경은 수행하지 않았다.')
    b.append(table(['설계 항목','이번에 완료한 계산','평가 단위'],[
        ['A1 음색 견고성','test-clean 전체 조건 23,125건, 미등록 질의 625건','25회 화자 조합; 반복된 화자·음원 사용'],
        ['A3 대상 화자 추출','400조건 × 2방법 = 800건','대상 존재 200·부재 200; 5회 화자 조합'],
        ['B2 신경망 채널 비교','200개 동일 혼합 × 11조건 = 2,200건','측정 응답 합성음의 2·4·8·16채널과 공간 대조군'],
        ['C1 문맥 교정','129개 평가 회의 × 14조건 = 1,806개 회의 조건','회의당 최대 12개 고정 대상 발화'],
        ['C2 오류 탐지','통제 오류 140조건 + 실제 오류 2,064조건','실제 오류는 516개 구간 × 4문맥'],
        ['C3 오디오 언어 모델','516개 평가 구간 × 7조건 = 3,612건','129개 회의에서 4개씩 고정한 구간'],
        ['C3 출력 형식의 별도 평가','129개 회의 × 2개 개발 요청문 = 258건 추가','각 회의의 첫 고정 구간; 기존 화자별 JSON 출력과 대응 비교'],
        ['D 기존 정보 결합','516개 구간 × 8조건 = 4,128건','같은 구간의 방법별 대응 비교'],
        ['D 공통 모델 특징 제거','516개 구간 × 8특징 조합 × 2화자 수 조건 = 8,256건','가중치·전사·시간·군집화 기준 동일'],
        ['운용 기준 보정','화자 식별 50조건·대상 존재 2방법·교정 수락 129회의','개발 자료에서 정한 기준을 평가 자료에 고정 적용']]))
    p('NOTSOFAR는 개발 회의 36개와 평가 회의 129개에서 회의별로 정렬상 첫 번째 7채널 장치를 선택했다. C3·D는 각 회의의 시간축에 균등하게 배치한 최대 20초 구간 4개를 사용하며, 결과를 보기 전에 516개 구간 목록을 저장했다. 새 확률 모델과 공통 모델은 개발 회의 24개로 학습하고 나머지 12개로 보정했다. 평가 회의는 이 두 집합과 겹치지 않는다. 다만 이 공개 평가 자료의 기본 음향 결과는 앞선 실행에서 이미 확인했으므로, 완전히 비공개로 유지된 최종 검증 자료라는 표현은 사용하지 않는다.')
    p('아래 C3·D 점수는 선택한 부분 구간의 평균이다. 공식 전체 녹음에서 전체 단어 수를 가중한 점수와 동일한 추정량으로 취급하지 않는다.')
    p('LibriSpeech dev-clean의 화자 ID 40개와 test-clean의 화자 ID 40개는 겹치지 않는다. 등록 음성과 질의 음성도 서로 다른 발화 파일에서 구성했다. 이는 이번 보정·평가 자료 사이의 분리이며, 사전 학습 모델이 과거에 어떤 화자를 학습했는지까지 보장하는 주장은 아니다. 자료의 공식 배포 정보는 <a href="https://www.openslr.org/12/">OpenSLR LibriSpeech</a>를 참조한다.')
    heading('14.2 개발 자료에서 고정한 화자 식별·대상 존재 기준')
    p('먼저 개발 자료와 다른 화자들로 구성한 test-clean에서 원래 음색 견고성 조건을 모두 실행했다. N은 등록된 식별 후보 수이고 K는 혼합의 동시 원음 수다. 아래 전체 조건 집계는 정해진 길이·겹침·SIR·음색 유사도 조건을 포함하며, 단일 음성과 혼합 조건의 수가 서로 다르므로 자료 전체를 하나의 무조건적인 정확도로 압축하지 않았다.')
    figure('identity_test_robustness')
    b.append(table(['등록 후보 N','동시 원음 K','질의 수','1위 식별 정확도 (%)','평균 코사인 차이','조건별 EER 평균 (%)','조건별 minDCF 평균'],[[r['N'],r['K'],r['trials'],pct(r['top1_accuracy']),number(r['margin'],4),pct(r['condition_mean_eer']),number(r['condition_mean_min_dcf'],4)] for r in s['A1']]))
    p('코사인 차이는 정답 후보의 유사도에서 가장 높은 비정답 후보의 유사도를 뺀 값이다. 표의 EER·minDCF는 각 하위 조건에서 계산한 값의 질의 수 가중 평균이며, 모든 점수를 합쳐 다시 계산한 하나의 EER·minDCF가 아니다. minDCF의 목표 사전확률은 0.01이다. 이 수치들은 평가 점수 분포의 기술 통계이며 실제 수락 기준을 평가 자료에서 선택하는 데 쓰지 않았다. 운용 기준의 별도 평가는 다음과 같다.')
    p('등록 후보들과 질의 음성의 최대 코사인 유사도를 등록 여부 점수로 사용했다. 개발 자료의 EER 기준과 개발 미등록 점수의 95백분위수 기준을 저장한 뒤, 평가 화자들에게 그대로 적용했다. 점수가 기준과 같으면 거절하고, 엄격하게 클 때만 수락한다. 평가 자료에서 기준을 다시 고르거나 오수락률을 목표값에 맞추지 않았다.')
    figure('heldout_identity')
    b.append(table(['길이 (초)','기준','고정 점수','등록 수락 (%)','미등록 오수락 (%)','등록 / 미등록 수'],[[r['duration'],'개발 EER' if 'eer' in r['rule'] else '개발 오수락 5%',number(r['threshold'],4),pct(r['true_positive_rate']),pct(r['false_positive_rate']),str(r['positive_examples'])+' / '+str(r['negative_examples'])] for r in s['identity_detection'] if r['N']==10]))
    p('대상 화자 추출의 존재 여부 점수는 출력 파형을 혼합음에 투영한 뒤 계산한 출력/입력 전력비다. 원래 디코더의 임의 진폭에 직접 기준을 적용하는 문제를 피하려는 점수이며, 화자 존재를 완벽하게 나타내는 확률은 아니다. 개발 자료의 대상 부재 200조건에서 95백분위수를 고정했다.')
    b.append(table(['방법','고정 전력비 (dB)','대상 존재 수락 (%)','대상 부재 오수락 (%)','존재 / 부재 수'],[[display(r['method']),number(r['threshold']),pct(r['true_positive_rate']),pct(r['false_positive_rate']),str(r['positive_examples'])+' / '+str(r['negative_examples'])] for r in s['target_presence_detection']]))
    if all(r['true_positive_rate']<.5 for r in s['target_presence_detection']):p('두 방법 모두 이 고정 기준에서는 실제로 대상이 있는 조건의 절반 이상을 거절했다. 낮은 오수락률만 보고 대상 존재 검출이 성공했다고 판단할 수 없다. 파형 추출 품질과 대상 존재 검출 능력은 별개의 결과이며, 현재 전력비 점수로 실용적인 존재 검출기를 검증했다는 결론은 내리지 않는다.')
    heading('14.3 독립 화자 자료의 대상 음성 추출')
    p('동시 원음 수 K=2/3, SIR −10/−5/0/+5/+10 dB, 등록 길이 1/3/5/10초, 대상 존재·부재를 같은 원음 조합에 대응시켰다. 대상 부재 조건은 혼합음 자체를 바꾸지 않고 등록 화자를 혼합에 없는 다른 사람으로 교체한다. SpeakerBeam과 등록 임베딩으로 분리 스트림을 고르는 방법에 같은 인식기와 진폭 처리를 적용했다. SI-SDR 참조는 8 kHz로 제한한 건조 원음이다.')
    figure('target_extraction_test')
    b.append(table(['방법','K','등록 길이 (초)','조건 / SI 정의 수','WER (%)','SI-SDRi (dB)','STOI','PESQ'],[[display(r['method']),r['K'],r['enrollment_seconds'],str(r['n'])+' / '+str(r['si_sdri_defined']),pct(r['wer']),number(r['si_sdri']),number(r['stoi'],3),number(r['pesq'],3)] for r in s['A3'] if r['target_present']]))
    b.append(table(['방법','K','대상 존재','조건 수','출력/입력 투영 전력비 (dB)','간섭음과 절대 코사인'],[[display(r['method']),r['K'],'예' if r['target_present'] else '아니오',r['n'],number(r['power_db']),number(r['interference_cosine'],4)] for r in s['A3_leakage']]))
    p('간섭 누설의 보조 지표는 추정 출력과 간섭 파형의 절대 코사인 유사도다. 0에 가까울수록 선형 파형 상관이 작지만, 이를 간섭 음성의 정확한 비율이나 사람이 듣는 누설 확률로 해석하지 않는다. 전력비는 출력 진폭을 혼합음에 투영하여 보정한 값이며, 대상 부재의 최종 오수락률은 14.2절의 개발 기준 고정 평가로 제시했다.')
    for r in [r for r in contrasts if r['study']=='A3_present']:
        scale=100 if r['metric']=='wer' else 1;unit='퍼센트포인트' if scale==100 else 'dB'
        p('SpeakerBeam − 분리 후 등록 음색 선택의 '+esc(r['metric'])+' 차이는 '+number(r['mean']*scale)+' '+unit+'이며, 5개 화자 조합을 묶어 계산한 95% 신뢰구간은 ['+number(r['low']*scale)+', '+number(r['high']*scale)+']이다. 적은 조합 수 때문에 모집단 일반화의 불확실성이 크다.')
    heading('14.4 같은 신경망을 사용한 채널 수 비교')
    p('고정된 단일 채널 Conformer를 각 마이크에 동일하게 적용했다. 0번 채널의 추정 마스크와 다른 채널의 추정 마스크 사이의 평균 절대 차이를 비용으로 하여 화자 순열을 맞춘 뒤, 사용할 마이크들의 마스크를 평균했다. 마스크만 기준 채널에 적용한 출력과, 같은 마스크로 목표·간섭 공분산을 추정한 Souden MVDR 출력을 비교했다. 모든 채널 조건에서 가중치는 동일하며 채널 수만큼 계산 비용이 늘어난다. M채널 조건은 PCM 번호 0부터 M−1까지의 관측을 사용한다. 최적 부분 배열을 검색한 결과가 아니며, 채널 수와 선택된 관측 위치가 함께 달라지는 비교다.')
    p('이 방법은 채널 수에 관계없이 같은 단일 채널 인코더를 사용할 수 있게 구성한 추가 비교다. 여러 채널의 위상을 함께 입력받도록 학습된 SpatialNet이나 별도의 16채널 신경망을 실행했다는 뜻은 아니다. 마스크 순열과 공분산은 구간 전체에서 추정하므로 미래 관측을 사용하는 비인과적 처리다. 최적 스트림 선택은 정답을 사용하는 채점용 대응으로 표시하며 실제 선택 정책의 성능과 구분한다.')
    figure('neural_channels_curve');figure('neural_phase_controls')
    b.append(table(['조건','조건 / SI 정의 수','WER (%)','SI-SDRi (dB)','STOI','PESQ','간섭 누설 (dB)','RTF'],[[display(r['condition']),str(r['n'])+' / '+str(r['si_sdri_defined']),pct(r['wer']),number(r['si_sdri']),number(r['stoi'],3),number(r['pesq'],3),number(r['leakage_db']),number(r['rtf'],3)] for r in s['neural']]))
    channel_rows=[next(r for r in s['neural'] if r['condition']==f'mvdr_{m}ch') for m in [2,4,8,16]]
    if any(b['wer']>a['wer'] for a,b in zip(channel_rows,channel_rows[1:])):p('이 표의 평균 WER 점추정치는 채널 수에 따라 단조롭게 감소하지 않았다. 따라서 이 실험이 채널을 더 사용하면 항상 좋아진다는 주장을 뒷받침하지는 않는다. 입력 위치의 구성과 마스크 추정·공분산 계산이 함께 영향을 주며, 대응 차이의 불확실성은 14.8절에 제시했다.')
    p('참조는 원래 혼합과 동일한 기준 마이크의 목표 음원 영상이다. 재구성한 0번 채널 파형이 저장된 원래 혼합과 수치 허용 오차 안에서 일치하는지 확인한 뒤 실행했다. 위상 대조군에서는 마스크에 남아 있는 채널 간 정보까지 제거하지 않으므로, 빔포머 관측 변화에 대한 민감도로 해석한다. RTF는 기록된 인코더·마스크·빔포머 비용으로 계산하며 ASR·모델 로딩을 포함한 서비스 지연이 아니다.')
    resource=s['neural_resources']
    b.append(table(['16채널 마스크 계산의 관측 단위','평균 시간 (초)','평균 GPU 에너지 (J)','최대 할당 메모리 평균 / 최댓값 (MiB)'],[[str(resource['cases'])+'개 혼합, 채널별 순차 추론',number(resource['encoder_seconds'],3),number(resource['gpu_joules']),number(resource['peak_torch_mib_mean'])+' / '+number(resource['peak_torch_mib_max'])]]))
    p('자원 표는 16개 채널의 마스크를 모두 계산하는 구간의 실측이다. 같은 마스크를 부분 배열 비교에 재사용했으므로 2·4·8채널의 에너지나 최대 메모리를 별도 측정한 값으로 해석하지 않는다. GPU 에너지는 해당 구간의 보드 전체 전력량이며 CPU 연산을 제외한다. 메모리는 PyTorch의 CUDA 할당량이며 ASR 런타임 등 다른 할당기는 제외한다. 최초 추론 준비 비용과 호스트 부하를 제거하지 않았으며 서비스의 실시간 지연 보장과는 다르다.')
    heading('14.5 문맥에 따른 화자 교정과 신뢰도 보정')
    p('원 설계대로 전사와 단어 시간을 고정하고 화자 ID 수정만 허용했다. 문맥 7종과 원래 모델 점수의 제공 여부 2종을 비교했다. 회의 전체의 모든 발화를 요청한 것은 아니며, 회의당 시간순으로 균등 선택한 최대 12개 대상 발화에 같은 조건을 적용했다. 수정하지 않은 나머지 단어도 회의 점수에 포함된다. 정답 문맥은 별도 oracle 조건이고, 일반 조건의 입력으로 사용하지 않았다.')
    figure('c1_context_test')
    b.append(table(['문맥','원 점수 제공','WDER 전 (%)','WDER 후 (%)','cpWER (%)','개선 단어','손상 단어','단어 대응률 (%)'],[[display(r['context']),'예' if r['confidence'] else '아니오',pct(r['wder_before']),pct(r['wder_after']),pct(r['cpwer']),r['repaired'],r['damaged'],pct(r['coverage'])] for r in s['C1']]))
    b.append(table(['문맥','원 점수 제공','수정 Precision (%)','기존 정답 손상 (%)','단어 구간 Confusion 전 (%)','단어 구간 Confusion 후 (%)'],[[display(r['context']),'예' if r['confidence'] else '아니오',pct(r['correction_precision']),pct(r['damage']),pct(r['confusion_before']),pct(r['confusion_after'])] for r in s['C1']]))
    p('수정 Precision은 정답 단어와 대응된 단어 중 화자 ID를 바꾼 수를 분모로, 그중 틀린 할당을 맞게 고친 수를 분자로 계산했다. 이미 맞던 할당을 유지한 변경이나 틀린 ID를 다른 틀린 ID로 바꾼 경우를 복구로 세지 않는다. 손상률의 분모는 교정 전 화자 ID가 맞던 대응 단어 수다. Confusion은 단어 구간을 발화 활동으로 간주한 보조 DER 성분이며, 전체 음성 활동을 평가한 공식 DER와 구분한다.')
    p('원 점수 제공과 확률 보정은 서로 다른 실험이다. 추가 보정에서는 단어 인식 확률, 임베딩 1·2위 차이, 누락 표시, 1위 유사도로 로지스틱 회귀를 학습하고 별도 개발 회의에서 isotonic regression을 적용했다. 보정된 기존 화자 정답 확률이 낮은 발화에 한해 ±2발화 문맥 교정을 수락했다. 개발 자료에서 기존 정답 단어 손상률 1% 이하라는 제약 아래 WDER가 가장 낮은 수락 기준을 정했다.')
    figure('confidence_calibration');quality=read(root/'speaker_confidence/reliability.json');frozen=read(root/'speaker_confidence/frozen_model.json')
    p('Brier score는 예측 확률과 정답 0/1 사이의 제곱오차 평균이다. ECE는 확률 구간별 예측 확률과 실제 정답률 차이의 가중 평균이다. 둘 다 작을수록 좋다. AUROC는 맞은 화자 할당과 틀린 화자 할당을 점수로 구별하는 순위 능력이며 클수록 좋다.')
    b.append(table(['항목','평가 결과'],[['고정 수락 기준',number(frozen['selected_threshold'],3)],['보정 평가 단어 수',quality['n']],['Brier score',number(quality['brier'],4)],['10구간 ECE',number(quality['ece10'],4)],['AUROC',number(quality['auroc'],4)]]))
    b.append(table(['조건','WDER (%)','cpWER (%)','기존 정답 단어 손상 (%)','화자 ID가 바뀐 단어 수'],[[display(r['condition']),pct(r['wder']),pct(r['cpwer']),pct(r['damage']),r['changed_words']] for r in s['confidence']]))
    if frozen['selected_threshold']==0:p('개발 자료의 선택 결과는 모든 수정을 거절하는 기준이었다. 따라서 이 수락 규칙의 출력은 교정 전 결과와 동일하며, 언어 교정을 통한 성능 향상으로 해석하지 않는다. 확률 보정의 품질은 별도의 Brier score·ECE·AUROC로 평가한다.')
    p('이 확률의 정답 사건은 인식 단어가 정답 단어와 대응된다는 조건 아래 화자 ID가 맞는지이다. 잘못 인식한 단어, 삽입, 누락된 발화의 확률까지 보정한 결과는 아니다. 교정 응답을 생성한 뒤 수락 여부를 정했으므로 이번 결과에서 디코딩 비용이 감소했다고 주장하지 않는다. C1은 요청을 묶어서 실행했고 배치 비용을 요청 수로 나누어 기록했다. 그 값을 단일 요청 지연으로 간주하거나 이전 단일 실행 시간과 직접 비교하지 않는다.')
    heading('14.6 실제 오류 탐지와 오디오 언어 모델')
    p('C2는 오류를 인위적으로 넣은 통제 실험과 실제 음향 파이프라인의 오류를 분리했다. 통제 실험은 첫 5개 평가 회의에서 오류 없음·누락·화자 교환·화자 병합·화자 분절·인식 오류·허위 삽입의 7종을 4문맥으로 평가했다. 실제 오류에서는 참조 단어 정렬로 정의한 누락·잘못된 화자 할당만 정답 사건으로 삼았으며, 제안된 문장이 존재한다는 이유로 음향 복구 성공으로 세지 않았다.')
    b.append(table(['주입한 오류','문맥','요청 수','유효 응답 (%)','유형 정답 / 전체 (%)','위치 일치 / 전체 (%)','정답 화자 제안 / 제안 수','내용 제안 WER (%) / 제안 수'],[[display(r['kind']),display(r['context']),r['n'],pct(r['valid']),pct(r['type_correct_all']),pct(r['localized_all']),str(r['correct_speaker_proposals'])+' / '+str(r['speaker_proposals']),pct(r['content_wer'])+' / '+str(r['content_proposals'])] for r in s['C2_injected'] if r['kind']!='no_error']))
    b.append(table(['오류 없는 대조군의 문맥','요청 수','유효 응답 (%)','유효 응답 중 허위 오류 제안 (%)'],[[display(r['context']),r['n'],pct(r['valid']),pct(r['negative_false_positive'])] for r in s['C2_injected'] if r['kind']=='no_error']))
    p('통제 오류의 유형 정답률과 위치 일치율은 형식 실패도 포함한 전체 요청 수를 분모로 한다. 화자·내용 제안은 실제 제안이 존재하여 채점할 수 있는 수를 따로 제시했다. 오류 없는 대조군의 허위 제안률은 유효 응답을 분모로 하므로 유효 응답률을 함께 읽어야 한다. 각 오류·문맥 조합은 5개 사례이므로 작은 비율 차이를 일반적인 모델 우열로 해석하지 않는다. 제안 문장의 WER가 낮아도 음향 재검증을 통과한 복구와 같지는 않다.')
    b.append(table(['문맥','유효 응답 (%)','제안 수','정답 사건 수','위치 일치 TP','Precision (%)','Recall (%)','무오류 대조 수','무오류 오탐 (%)'],[[display(r['context']),pct(r['valid']),r['proposals'],r['reference_events'],r['true_positives'],pct(r['precision']),pct(r['recall']),r['negative_cases'],pct(r['negative_false_positive_rate'])] for r in s['C2']]))
    p('실제 오류 실험의 정상 문맥은 다른 선택 구간에서 관측한 ASR 전사이며 정답 전사가 아니다. 문맥 화자 ID는 구간별로 독립이라고 모델에 명시했다. 위치 일치 TP는 오류 종류가 같고 시간 구간 IoU가 0.5 이상인 제안과 정답 사건을 일대일로 대응한 수다. 누락·잘못된 화자 할당 이외의 제안은 별도 원자료에 남기며 검증되지 않은 정답으로 세지 않는다.')
    b.append(table(['문맥','정답 화자 제안 / 채점 수','내용 제안 수','평균 제안 WER (%)','위치 일치 제안 수','S 재검증 성공 (%)','A+S 재검증 성공 (%)','A+S+L 재검증 성공 (%)'],[[display(r['context']),str(r['speaker_correct'])+' / '+str(r['speaker_proposals']),r['content_proposals'],pct(r['content_wer']),r['matched_proposals'],pct(r['verified_S']),pct(r['verified_A+S']),pct(r['verified_A+S+L'])] for r in s['C2']]))
    b.append(table(['문맥','판단 유보','음향 재검증 요청','교정 제안','기타·형식 실패','정답 판정 밖의 오류 제안 수'],[[display(r['context']),r['action_abstain'],r['action_acoustic_reverification'],r['action_propose_correction'],r['action_other'],r['unadjudicated_issues']] for r in s['C2']]))
    p('화자·내용 제안 점수는 위치가 맞게 대응되고 해당 제안이 존재한 경우에 한정되므로 분모를 함께 제시했다. 재검증 성공률은 맞게 찾아낸 사건에서 이미 별도로 계산한 D의 S·A+S·A+S+L 출력이 화자 대응·WER≤0.2·시간 IoU≥0.5를 충족한 비율이다. 모델의 재검증 요청만으로 성공을 인정하지 않았다. 모든 대조 출력을 미리 계산했으므로 실제 선택 실행의 비용 절감이나 최종 적응형 시스템의 성공률은 아니다.')
    p('C3는 원래의 화자별 JSON 출력 요청과 Qwen2-Audio-7B-Instruct의 4-bit NF4 실행 조건을 유지했다. T0는 인식 전사만 받는 텍스트 모델, T1은 원래 단일 채널, T2는 원래 단일 채널과 ASR 힌트, T3는 공간 분리 출력 중 에너지가 가장 큰 스트림, T4는 분리된 세 스트림 각각의 오디오 입력이다. T3 선택에는 정답을 사용하지 않는다. 추가 조건은 잘못된 힌트와 정답 전사다.')
    p('정답 전사 조건도 입력으로 정답 텍스트를 주는 조건이며 출력 단어와 화자 ID를 정답으로 고정하지는 않는다. 따라서 그 cpWER를 달성 가능한 성능의 엄밀한 상한으로 취급하지 않는다. C1의 화자 ID만 바꾸는 제한과 달리 C3의 생성 출력은 내용과 형식 모두에서 오류를 만들 수 있다.')
    p('잘못된 힌트는 정답 전사의 첫 단어를 spaceship으로 바꾸어 구성했다. 나머지 힌트에는 정답 전사가 들어가므로 일반 ASR 힌트와 같은 정확도의 입력이 아니다. 따라서 두 조건의 차이를 잘못된 단어 하나의 순수한 효과로 해석하지 않는다. 해당 토큰의 출력 여부는 참조 정렬·형식 실패와 함께 살펴보는 보조 지표다.')
    figure('c3_quality_format')
    b.append(table(['조건','WER (%)','cpWER (%)','형식 준수 (%)','겹침 단어 Recall (%)','출력 ID 수 일치 (%)','삽입 비율 (%)'],[[display(r['condition']),pct(r['wer']),pct(r['cpwer']),pct(r['valid_schema']),pct(r['overlap_recall']),pct(r['speaker_count_accuracy']),pct(r['unsupported_insertion_proxy'])] for r in s['C3']]))
    b.append(table(['조건','평균 처리 시간 (초)','평균 GPU 에너지 (J)','평균 최대 PyTorch CUDA 할당 (MiB)'],[[display(r['condition']),number(r['seconds']),number(r['gpu_joules']),number(r['peak_torch_mib'])] for r in s['C3']]))
    p('출력 ID 수 일치는 파싱 후 구성한 화자 ID의 수를 센 값이다. 형식 위반 응답을 미지정 화자 하나로 채점한 경우도 포함하며, T4는 스트림마다 별도 ID 접두어를 붙인다. 따라서 이 일치율만으로 모델의 안정적인 화자 수 추정 능력을 주장하지 않는다. 메모리는 PyTorch가 CUDA에 할당한 최대량이며 전체 장치 사용량·CPU 메모리·다른 런타임의 할당까지 포함하는 지표는 아니다.')
    p('형식 오류와 인식 오류는 구분해서 보고한다. 형식이 맞지 않은 응답을 빈 출력으로 지워 오류를 숨기지 않고 원문을 하나의 미지정 화자 전사로 채점했다. 삽입 비율은 정답 단어 정렬에 근거한 대리 지표이며 사람이 듣고 확인한 환각률이 아니다. 겹침 단어 Recall도 모델의 정확한 단어 시간을 가정하지 않고 정답의 겹침 단어 집합과 화자 순열 정렬로 계산한다. GPU 에너지는 계측된 GPU 보드 에너지이며 CPU·전체 시스템 전력을 포함하지 않는다.')
    p('개발 자료에서 확인된 출력 형식 문제를 별도로 평가하기 위해, 평가 회의 129개의 첫 고정 구간에 개발 단계의 두 요청문을 그대로 적용했다. 일반 전사 요청과 단일 text 키의 JSON 요청이다. 추가 구간 목록과 요청문은 이번 평가의 ALM 응답이 생성되기 전에 저장했다. 모델·양자화·생성 설정은 같다. 원래의 화자별 JSON 결과를 교체하거나 가장 좋아 보이는 출력만 골라 채점하지 않았다.')
    figure('c3_format_generalization')
    b.append(table(['요청 형식','회의 수','단어 다중집합 Recall (%)','95% CI (%)','추가 단어 / 참조 단어 (%)','요청 구조 준수 (%)','평균 시간 (초)'],[[display(r['condition']),r['n'],pct(r['lexical_recall']),'['+pct(r['low'])+', '+pct(r['high'])+']',pct(r['extra_per_reference']),pct(r['valid_schema']),number(r['seconds'])] for r in s['C3_format']]))
    for r in [r for r in contrasts if r['study']=='C3_format']:p(display(r['right'])+'의 단어 Recall − 기존 화자별 JSON의 차이는 '+pct(r['mean'])+'퍼센트포인트이고, 129개 회의 대응 부트스트랩 95% 신뢰구간은 ['+pct(r['low'])+', '+pct(r['high'])+']이다.')
    p('단어 다중집합 Recall은 각 단어가 참조와 출력에 등장한 횟수 중 작은 값을 합한 뒤 참조 단어 수로 나눈다. 따라서 순서와 화자 ID가 틀려도 단어 자체가 있으면 대응할 수 있다. 추가 단어 비율도 같은 대응에서 남은 출력 단어 수를 사용하므로 사람이 확인한 환각률이 아니다. 일반 전사 요청에는 JSON 구조를 요구하지 않았으므로 구조 준수율을 미정의로 둔다. 이 별도 실험은 출력 지시의 영향을 평가하며 화자별 전사 능력이 검증되었다는 뜻은 아니다.')
    heading('14.7 기존 정보 결합과 공통 모델의 특징 제거')
    p('기존 D 파이프라인은 같은 516개 구간에서 None, A, S, L, A+S, A+L, S+L, A+S+L을 비교했다. 조건별 음성 인식·분리·군집화의 차이를 포함하는 구현 비교이므로 정보 자체의 순수 인과 효과라고 해석하지 않는다. 아래 복구·손상의 기준은 단일 채널 ASR와 익명 화자 하나를 사용하는 None 조건이다. A 기준을 포함한 다른 방향의 대응 비교도 원표에 저장했다. 기존 정답 손상, 누락 복구, 화자별 최악 오류와 계산 비용을 함께 평가한다.')
    figure('d_test')
    b.append(table(['조건','cpWER (%)','95% CI (%)','단어 구간 DER (%)','복구 (%)','손상 (%)','최악 화자 WER (%)','최악 화자 평가 가능 구간'],[[display(r['condition']),pct(r['cpwer']),'['+pct(r['low'])+', '+pct(r['high'])+']',pct(r['der']),pct(r['recovery']),pct(r['damage']),pct(r['worst_speaker_wer']),r['worst_eligible']] for r in s['D']]))
    b.append(table(['조건','기준의 내용 누락 발화 수','누락 발화 복구 Recall (%)','평균 처리 시간 (초)'],[[display(r['condition']),r['baseline_missing'],pct(r['missing_recovery']),number(r['seconds'],3)] for r in s['D']]))
    p('내용 누락 발화의 복구 Recall은 기준 방법에서 내용 누락으로 판정된 참조 발화를 분모로 하여 모든 구간의 성공 수를 합산했다. 일반적인 조건부 복구율은 화자 오류 등 다른 실패까지 포함하므로 두 지표를 구분한다. 분모가 없는 경우에는 미정의로 표시한다.')
    p('최악 화자 오류는 참조 발화량이 50단어 이상인 화자에게만 정의한다. 최대 20초 구간에서는 이 조건을 충족하지 않는 경우가 많으므로 평가 가능한 구간 수를 함께 제시했다. 정의되지 않은 값을 0으로 채우지 않았다. 오류 집합의 교집합·차집합과 모든 방향의 복구·손상 원표도 보존했다. 정답을 사용하여 각 발화에서 가장 좋은 방법을 고르는 선택의 성공률은 '+pct(s['D_oracle']['success_rate'])+'%이다. 이는 실제 운용 정책의 성능이 아니다.')
    b.append(table(['조건','50단어 이상 화자·회의 수','선택 구간 집계 최악 WER (%)','성능 하위 20% 평균 WER (%)'],[[display(r['condition']),r['eligible_speaker_meeting_pairs'],pct(r['worst_wer']),pct(r['worst_quintile_mean'])] for r in s['D_worst_speaker']]))
    p('이 추가 표는 같은 회의의 네 선택 구간에서 정답 화자별 단어·오류 수를 합쳐 50단어 기준을 적용한다. 각 구간에서 계산한 최적 화자 대응을 사용하므로 전체 회의의 연속적인 ID 유지 성능을 뜻하지 않는다. 대응되지 않은 추정 화자의 삽입은 전체 cpWER에 남겨 두며 특정 정답 화자에게 임의로 배분하지 않는다. 하위 20%는 적격 화자·회의 쌍 중 오류율이 큰 순서로 올림하여 선택한다.')
    figure('recovery_damage_cost')
    b.append(table(['언어 교정 조건','JSON 준수 (%)','객체 해석 가능 (%)','판단 유보 (%)','512토큰 한도 도달 (%)','실제 ID 변경 단어 수','ID 변경이 있는 구간 (%)'],[[r['condition'],pct(r['strict_json']),pct(r['parsed_object']),pct(r['abstained']),pct(r['output_limit_reached']),r['changed_words'],pct(r['changed_case_rate'])] for r in s['D_language_generation']]))
    p('언어 교정의 형식 불이행·판단 유보·실제 변경 여부도 별도로 기록했다. 객체 해석은 일부 Python 리터럴을 데이터로 읽는 보조 파싱을 포함하므로 엄격한 JSON 준수와 다르다. 512토큰 한도 도달은 그 길이까지 생성됐다는 뜻이며, 그 사실만으로 응답이 반드시 잘렸다고 판정하지 않는다. 각 언어 교정 전후의 단어와 시간 경계가 같은지도 확인했다. 형식 실패나 수정 미적용이 포함된 파이프라인 결과를 언어 정보 자체의 한계로 단정하지 않는다.')
    p('추가 공통 모델은 고정 ASR 구간 사이의 동일 화자 확률을 추정하는 하나의 신경망이다. A는 ECAPA 임베딩 코사인 유사도, S는 7채널의 주파수 대역별 복소 coherence·상대 레벨 특징 유사도, L은 고정 Qwen 텍스트 표현 유사도다. 모든 조건은 시간 간격과 길이 비율을 공통 입력으로 받는다. None도 공통 ASR와 시간 정보를 가지므로 정보가 완전히 없는 무작위 시스템을 뜻하지 않는다.')
    p('A는 각 ASR 구간의 앞부분 최대 4초에서 구한 192차원 ECAPA 표현이다. S는 200–6,500 Hz의 8대역, 기준 마이크와 나머지 6개 마이크의 쌍, 복소 coherence의 실수·허수와 상대 전력차를 결합한 144차원 표현이다. L은 앞뒤 최대 2개 ASR 구간의 전사를 문맥으로 넣고, 현재 구간 토큰의 Qwen 은닉 표현을 평균한다. 화자 ID나 정답 전사는 L 입력에 넣지 않는다. 이 세 표현의 구간 쌍 코사인 유사도 3개, 특징 제공 표시 3개, 시간·길이 특징 2개가 MLP의 8개 입력이다.')
    training=read(root/'common_backbone/training.json');decision=read(root/'common_backbone/frozen_decision.json')
    p('학습 가능한 모델은 8→32→16→1 ReLU MLP로 '+str(training['parameters'])+'개 매개변수를 가진다. 고정된 대규모 특징 인코더의 매개변수는 이 수에 포함하지 않는다. 여덟 특징 제공 조합을 같은 가중치로 함께 60 epoch 학습했다. 별도 개발 회의의 평균 단어 구간 DER로 하나의 군집화 기준 '+number(decision['threshold'],2)+'을 골랐으며 평가 시 모든 조합에 동일하게 사용했다. 학습 정답은 단어 대응률과 화자 순도가 충분한 구간 쌍에 한정했지만, 평가에서는 모호한 구간을 삭제하지 않았다.')
    figure('common_test')
    b.append(table(['특징 조건','화자 수','cpWER (%)','95% CI (%)','단어 구간 DER (%)','tcpWER (%)'],[[r['condition'].rsplit('_',1)[0],'정답 제공' if r['condition'].endswith('_known') else '미지',pct(r['cpwer']),'['+pct(r['low'])+', '+pct(r['high'])+']',pct(r['der']),pct(r['tcpwer'])] for r in s['common']]))
    b.append(table(['특징 조건과 화자 수 제공 여부','50단어 이상 화자·회의 수','선택 구간 집계 최악 WER (%)','성능 하위 20% 평균 WER (%)'],[[display(r['condition']),r['eligible_speaker_meeting_pairs'],pct(r['worst_wer']),pct(r['worst_quintile_mean'])] for r in s['common_worst_speaker']]))
    p('모든 특징 조건에서 전사와 시간 경계가 동일한지 확인했다. 따라서 이 비교는 화자 할당에 관한 특징 제거 실험이며, 빠진 내용을 새로 복구하는 능력은 평가하지 않는다. ASR 구간 안에서 두 사람이 겹치는 경우 한 구간에 하나의 화자 ID만 붙일 수 있다는 한계도 있다. 화자 수 정답 제공 조건은 별도 oracle 비교다. 이 작은 공통 모델이 가능한 모든 A/S/L 결합 구조를 대표하지는 않는다.')
    heading('14.8 대응 비교의 불확실성과 해석 범위')
    p('주요 대응 차이는 같은 입력의 오른쪽 조건 − 왼쪽 조건으로 정의했다. 오류율 차이가 음수이면 오른쪽 조건의 개선이다. 회의 자료는 회의별 평균을 계산한 뒤 회의를 2,000회 복원 추출한다. 합성 자료는 같은 화자 조합의 조건을 묶어 반복 번호 단위로 복원 추출했다. 모든 계산은 고정 난수 시드 20261116을 사용한다. 아래 구간은 각 대조별 95% 구간이며 여러 대조를 동시에 보장하는 다중비교 보정 구간은 아니다.')
    selected=[r for r in contrasts if (r['study'] in ['D','common'] and r['left'].startswith('A+S')) or r['study']=='confidence' or (r['study']=='neural' and r['metric']=='wer')]
    b.append(table(['실험','왼쪽','오른쪽','지표','평균 차이 (pp)','95% CI (pp)','군집 수'],[[r['study'],display(r['left']),display(r['right']),r['metric'],pct(r['mean']),'['+pct(r['low'])+', '+pct(r['high'])+']',r['clusters']] for r in selected]))
    for study,left,right,label in [
        ('D','A+S','A+S+L','기존 파이프라인에서 언어 교정을 추가한 효과'),
        ('common','A+S_unknown','A+S+L_unknown','공통 모델에서 언어 특징을 추가한 효과'),
        ('confidence','before','gated','신뢰도 기준을 적용한 문맥 교정의 효과'),
        ('neural','mvdr_2ch','mvdr_16ch','같은 신경망과 MVDR에서 2채널을 16채널로 늘린 효과')]:
        r=next(v for v in contrasts if v['study']==study and v['left']==left and v['right']==right and v['metric'] in ['cpwer','wder','wer'])
        interpretation=('오류율 감소 방향의 구간이다.' if r['high']<0 else '오류율 증가 방향의 구간이다.' if r['low']>0 else '구간이 0을 포함하므로 이 표본만으로 일관된 개선을 확인했다고 말할 수 없다.')
        p('<strong>'+label+':</strong> '+esc(r['metric'])+'의 평균 차이는 '+pct(r['mean'])+'퍼센트포인트이고 95% 신뢰구간은 ['+pct(r['low'])+', '+pct(r['high'])+']이다. '+interpretation+' 이 해석은 해당 자료·처리 방법과 위에 명시한 비교 범위에 한정한다.')
    p('표본 수는 작은 유의확률을 얻기 위해 결과를 보고 늘리지 않았다. 합성의 기본 5회 조합은 실행했지만 충분한 통계적 검정력을 보장하는 표본 수 산정까지 완료했다는 뜻은 아니다. 방·배열 기하·화자·세션이 모두 독립인 하나의 범용 평가도 아니다. 공개 회의, 다른 화자의 clean 음성, 측정 전달응답을 이용한 합성이라는 서로 다른 일반화 축으로 해석한다.')
    if s.get('planning'):
        p('개발 자료의 대응 차이 분산으로 양측 유의수준 0.05, 명목 검정력 80%의 정규 근사 계획도 계산했다. 아래 표는 효과 크기를 미리 가정했을 때 필요한 독립 군집 수의 근사치다. 관측된 효과 크기로 사후 검정력을 계산한 값이 아니다. 특히 5개 합성 조합에서 추정한 분산은 불안정하며, 화자가 재사용되는 조합을 완전히 독립적인 새 화자로 간주할 수 없다.')
        b.append(table(['개발 비교','개발 군집 수','가정 효과 (pp)','필요 군집 수 근사','실행 평가 군집 수','최소 탐지 차이 근사 (pp)'],[[r['study'],r['pilot_clusters'],pct(r['effect_size']),r['normal_approx_required_clusters'],r['planned_test_clusters'],pct(r['normal_approx_minimum_detectable_difference'])] for r in s['planning']]))
    heading('14.9 원 설계에 대해 남아 있는 범위와 재현 자료')
    p('이번 표의 계산은 모두 저장된 결과와 예정 조건 목록을 대조한 뒤 보고서에 포함했다. 실행 점검 '+str(len(audited['checks']))+'개를 통과했다는 사실은 수치적 성능이 우수하다는 뜻이 아니라, 선언한 소프트웨어 비교의 산출물이 빠지지 않았다는 뜻이다.')
    b.append(table(['남은 항목','원인·상태'],[
        ['UMA-16 실제 거리·이동·방 변경, 실측 DoA 혼동 행렬','배치 유지·새 재생 중단 조건 및 독립 좌표 정답 부재. 합성 결과로 완료 처리하지 않음.'],
        ['10개 출력 전체의 동시 도착 및 실제 음성 285조건','마지막 완료 진단은 2/10 통과; 실제 음성 조건 미실행. 중단된 장치 작업은 재개하지 않음.'],
        ['WOLF의 공식 전사·발화 시간 성능','사람이 확인한 주석이 없음. 기존 자동 전사 기반 수치는 미검증 탐색 결과로 유지.'],
        ['사람이 확인한 환각·청취 품질 판정','정답 정렬에 의한 대리 지표와 STOI/PESQ는 계산했으나 독립 청취 평가가 아님.'],
        ['확증적 통계 설계','개발 분산에 근거한 필요 군집 수와 탐지 차이 근사는 계산했다. 기본 반복·공개 평가 자료 범위에서 검정력 달성을 보장하지 않음.'],
        ['§19 최종 적응형 처리 구조','문서에 후속 연구로 명시된 개발 방향. 이번 공통 모델과 교정 수락 규칙만으로 전체 구조가 완성됐다고 하지 않음.']]))
    p('추가 실험의 고정 구간·자료 분리·기준은 results/extension_20261116의 protocol.json, frozen_test_cases.json, frozen_calibration.json, confidence_protocol.json에 있다. 단계별 명령·코드 사본·해시·로그·GPU 기록과 원 응답도 같은 실행 폴더에 보존했다. 신경망 채널 비교의 1조건 사전 검사는 전체 실험의 독립 표본으로 더하지 않았다.')
    p('상세 원표와 점검 결과: <a href="../../extension_20261116/report/research_extension.html">추가 실험 보고서와 CSV 목록</a>. 앞선 실행 결과와 정정 기록은 본 보고서의 1–13절에 보존했다. 개발 자료의 결과를 이번 평가 결과로 덮어쓰지 않는다.')
    fragment=''.join(b);(out/'section.html').write_text(fragment)
    links=''.join('<li><a href="'+esc(p.name)+'">'+esc(p.name)+'</a></li>' for p in sorted(out.glob('*.csv')))
    css='body{font:15px/1.8 "Noto Sans CJK KR",sans-serif;color:#213440;margin:0;background:#eef2f4}main{max-width:1080px;background:white;margin:24px auto;padding:45px}h1{font-size:30px}h3{font-size:22px;margin-top:45px;border-bottom:2px solid #337b95}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:8px;border-bottom:1px solid #dbe3e8;text-align:left}th{background:#eaf1f4}.table{overflow:auto}figure{margin:30px 0;break-inside:avoid}figure svg{width:100%;height:auto}figcaption{font-size:12px}a{color:#17647f}@media print{body{background:white;font-size:10pt}main{padding:0;margin:0}h3{break-before:page}table{font-size:8pt}}@page{size:A4;margin:16mm}'
    (out/'research_extension.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>추가 소프트웨어 실험 상세 보고서</title><style>'+css+'</style><main><h1>추가 소프트웨어 실험 상세 보고서</h1><p>'+esc(datetime.now().astimezone().isoformat())+'</p>'+fragment+'<h3>원표와 실행 점검</h3><ul>'+links+'<li><a href="execution_audit.json">실행 점검</a></li><li><a href="paired_contrasts.json">대응 차이 신뢰구간</a></li><li><a href="summaries.json">전체 집계</a></li></ul></main></html>')

def run(args):
    root=Path(args.run).resolve();out=root/'report';out.mkdir(parents=True,exist_ok=True)
    audited=audit(root);data,summaries,contrasts=collect(root,out);figs=figures(root,out,data,summaries);render(root,out,summaries,contrasts,figs,audited)
    dump(out/'completion.json',dict(status='completed',audit_checks=len(audited['checks']),figures=len(figs),csv_files=len(list(out.glob('*.csv'))),protocol_sha256=sha(root/'protocol.json'),threshold_sha256=sha(root/'frozen_calibration.json'),scope='Additional software experiments; physical and human annotation requirements remain explicit',time=datetime.now().astimezone().isoformat()))
    # Existing report is the user-facing artifact; keep an immutable prior copy.
    main=root.parent/'completion_20261116/report';archive=root/'prior_report_snapshot';archive.mkdir(exist_ok=True)
    import shutil
    for name in ['research_report.html','research_report.pdf','research_report_receipt.json','requirements.json','requirements.csv','index.html']:
        if (main/name).exists() and not (archive/name).exists():shutil.copy2(main/name,archive/name)
    from .completion_report import run as refresh_report
    from types import SimpleNamespace
    refresh_report(SimpleNamespace(run=str(root.parent/'completion_20261116'),prior=str(root.parent/'recovery_20261116')))
    dump(root/'completion.json',dict(status='completed',software_scope_complete=True,physical_scope_complete=False,human_WOLF_reference_available=False,report=str(main/'research_report.html'),pdf=str(main/'research_report.pdf'),report_sha256=sha(main/'research_report.html'),pdf_sha256=sha(main/'research_report.pdf'),audit_checks=len(audited['checks']),time=datetime.now().astimezone().isoformat()))
    readme=root.parent.parent/'README.md';text=readme.read_text();start=text.find('**최신 요청: 소프트웨어 실험 확대 실행 중.**')
    if start>=0:
        end=text.index('\n\n',start)
        text=text[:start]+'**소프트웨어 확대 실험과 통합 보고서 갱신을 완료했다.** 129개 평가 회의의 C1/C2/C3/D, 다른 화자의 A1/A3, 고정 검출·교정 수락 기준, 측정 응답 합성음의 2·4·8·16채널 신경망 비교, 같은 모델의 여덟 특징 조합을 실행했다. [상세 보고서 14절](results/latest/report/research_report.html#extension), [원표·추가 그래프](results/extension_20261116/report/research_extension.html), [실행 점검](results/extension_20261116/report/execution_audit.json)을 참조한다. 원 설계의 현장 실측·WOLF 사람 주석·후속 연구 구조까지 완료했다는 뜻은 아니다. 새 재생·녹음·믹서 접근은 수행하지 않았다.'+text[end:]
        readme.write_text(text)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);run(p.parse_args())
