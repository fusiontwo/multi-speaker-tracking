"""Publish the local four-corpus evaluation and research findings from measured artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image
from reportlab.platypus import PageBreak

from evaluation.io import digest, read_jsonl
from scripts.reports import Report
from scripts.serial_experiments import save


M=Path('results/metrics')
F=Path('results/failure_analysis')
O=Path('results/observations')
T=Path('results/tables')
CONFIG=Path('configs/local_closeout.json')
RAW=M/'notsofar_native_whisper/test/scores/summary.json'
NSD=M/'notsofar_challenge_sc_nsd/test/scores/summary.json'
ARRAY=M/'arraydps_local_notsofar/summary.json'
TIMING=M/'notsofar_native_whisper/test/timing_80_meetings/summary.json'
TABLE=T/'local_baseline_dataset_status.csv'
PERF=T/'local_baseline_metrics.csv'
READINESS=T/'local_model_readiness.csv'
AUDIT=Path('results/recovery_oracle/notsofar_sc_array/reaudit')
FIGURES={
    'local_closeout/local_failure_profile':'experiments/local_failure_figure.py',
    'phasecoder_full_split_comparison':'experiments/phasecoder_full_analysis.py',
    'libricss_joint_activity_heatmap':'experiments/libricss_joint_failure.py',
    'local_closeout/notsofar_oracle_audit':'experiments/notsofar_oracle_figure.py',
    'estimated_spatial_channel_pareto':'experiments/spatial_channel_budget.py',
    'notsofar_separated_word_risk_test_scores_first_pair':'experiments/notsofar_separation_damage.py',
}
DATA_NAMES={'libricss':'LibriCSS','notsofar':'NOTSOFAR','mcorec':'MCoRec','wolf':'WOLF'}


def load(p):
    return json.loads(Path(p).read_text())


def model_tables(config):
    regressions=load('results/logs/local_baseline_tests/summary.json')
    rows=[]
    assessments=[]
    for model in config['models']:
        n=model['id']
        if digest(Path('results/logs/local_baseline_tests')/(n+'.log'))!=regressions[n]['log_sha256']:raise ValueError(n)
        evidence={p:digest(p) for p in model['proof']}
        axes=model['readiness']
        spec=Path('docs/specs')/(n+'.md')
        files=[spec,Path(axes['inference_entry'])]
        if axes['training_entry']:files.append(Path(axes['training_entry']))
        evidence.update({str(path):digest(path) for path in files})
        assessments.append(dict(model=model['name'],**axes,spec=str(spec),
            test_only=regressions[n]['result'],evidence_sha256=json.dumps(evidence,sort_keys=True)))
        for dataset,(state,note) in zip(config['datasets'],model['cells'],strict=True):
            if dataset=='notsofar' and n=='arraydps' and ARRAY.exists():
                state='representative measured'; note='Local real meeting, four-second two-speaker crop. Raw and separated cpWER on identical bandwidth with oracle source count.'
                evidence[str(ARRAY)]=digest(ARRAY)
            rows.append(dict(model=model['name'],dataset=dataset,local_status=state,evaluation_or_reason=note,
                implementation=model['implementation'],weights=model['weights'],unit_tests=regressions[n]['result'],
                equation_map='docs/specs/'+n+'.md',model_evidence=json.dumps(evidence,sort_keys=True)))
        if not (Path('docs/specs')/(n+'.md')).is_file():raise FileNotFoundError(n)
    if len(rows)!=28 or len({(r['model'],r['dataset']) for r in rows})!=28:raise ValueError('Incomplete local matrix')
    pd.DataFrame(assessments).to_csv(READINESS,index=False)
    pd.DataFrame(rows).to_csv(TABLE,index=False)
    return rows


def measured_metrics():
    rows=[]
    def add(model,corpus,split,condition,metric,value,unit,n,scope,path):
        rows.append(dict(model=model,dataset=corpus,split=split,condition=condition,metric=metric,value=value,
                unit=unit,instances=n,scope=scope,source=str(path)))
    for domain in ('libricss','notsofar'):
        for name in ('baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline'):
            root=M/'beyond_der_local'/name/domain;path=root/'metrics.jsonl'
            if digest(path)!=load(root/'completion.json')['metrics_sha256']:raise ValueError(path)
            d=pd.DataFrame(read_jsonl(path));den=d.reference_speaker_seconds.sum()
            for k,v,u in [('DER',(d.miss_seconds+d.false_alarm_seconds+d.confusion_seconds).sum()/den,'fraction'),
                          ('MI',d.miss_seconds.sum()/den,'fraction'),('FA',d.false_alarm_seconds.sum()/den,'fraction'),
                          ('CF',d.confusion_seconds.sum()/den,'fraction'),('JER',d.JER.mean(),'recording mean fraction'),
                          ('count MAE',(d.estimated_count-d.reference_count).abs().mean(),'speakers'),
                          ('RTF',d.runtime_seconds.sum()/d.audio_seconds.sum(),'wall s / audio s'),
                          ('peak allocated GPU memory',d.peak_gpu_allocated_bytes.max()/2**20,'MiB')]:
                add('Beyond DER',domain,'test',name,k,v,u,len(d),'Locally trained. Full recordings, zero collar, overlap included. Runtime covers audio read through decoding.',path)
    for dirname,split in [('mcorec_development_diarization','dev'),('mcorec_roster','test')]:
        path=M/dirname/'summary.json';src=load(path)
        for r in src['profiles' if split=='dev' else 'conditions']:
            values=({'DER':(r['DER'],'fraction'),'JER':(r['mean_session_JER'],'recording mean fraction'),
                     'count MAE':(r['first_stop_MAE'],'speakers')} if split=='dev' else
                    {'exact target roster size':(r['exact_matches']/67,'fraction'),'target roster MAE':(r['mean_absolute_difference'],'participants')})
            values['RTF']=(r['RTF'],'wall s / audio s')
            for k,(v,u) in values.items():
                add('Beyond DER','mcorec',split,r['profile'],k,v,u,25 if split=='dev' else 67,'Development used in model selection; test has rosters only.',path)
    path=M/'spatialnet_thousand_updates_libricss/all/summary.json';d=load(path)
    for k,v,u in [('raw WER',d['conditions']['all']['raw_WER'],'fraction'),('separated WER',d['conditions']['all']['separated_WER'],'fraction'),
                  ('RTF',d['RTF'],'wall s / audio s'),('peak allocated GPU memory',d['peak_torch_bytes']/2**20,'MiB')]:
        add('SpatialNet','libricss','test','Small, 1,000 updates',k,v,u,4479,'Intermediate checkpoint, utterance-wise reference stream choice. Native ASR.',path)
    path=M/'phasecoder_full_probe/summary.json';d=load(path)
    for r in d['feature_summary']:
        add('PhaseCoder' if r['feature']=='PhaseCoder' else 'spatial comparator','notsofar',r['split'],r['feature'],'identity accuracy',r['mean'],'fraction',r['n'],'250 ms identity probes with oracle enrollment and nominal geometry.',path)
    path=M/'arraydps_recipe_comparison/summary.json'
    for r in load(path)['aggregate']:
        if r['action'] in ('raw','released'):
            for k,v,u in [('cpWER',r['cpWER'],'fraction'),('RTF',r['warm_processing_RTF'],'warm wall s / audio s'),('peak allocated GPU memory',r['peak_gpu_GiB'],'GiB')]:
                if v is not None:add('ArrayDPS','libricss','dev',r['action'],k,v,u,r['cases'],'Ten oracle crops from one parent. Same locked ASR.',path)
    if ARRAY.is_file():
        a=load(ARRAY)
        for action,v in a['outputs'].items():
            sc=v['cpwer']
            add('ArrayDPS','notsofar','test',action,'cpWER',sc['errors']/sc['length'],'fraction',1,a['scope'],ARRAY)
            add('ArrayDPS','notsofar','test',action,'ASR processing time',v['ASR_s'],'s',1,a['scope'],ARRAY)
        for key,unit in [('RTF','wall s / audio s'),('peak_gpu_memory_bytes','bytes')]:
            add('ArrayDPS','notsofar','test','separation',key,a['sampler'][key],unit,1,a['scope'],ARRAY)
    path=M/'estimated_spatial_channels/summary.json'
    for r in load(path)['aggregate']:
        if r['scope']=='all':
            add('MCA spatial component','libricss',r['split'],r['profile'],'DER',r['DER'][0],'fraction',r['recordings'],'Fixed channel subsets and estimated prior.',path)
    path=NSD if NSD.exists() else NSD.parent.parent/'scores_first_pair/summary.json'
    for r in load(path)['profiles']:
        for k,unit in [('DER','fraction'),('mean_device_JER','fraction'),('mean_device_count_AE','speakers'),('organizer_tcpWER','fraction'),('combined_stage_RTF','wall s / audio s')]:
            add('MCA predecessor','notsofar','test',r['profile'],k,r[k],unit,r['meetings'],'Two physical recordings per meeting; device-weighted word totals.',path)
    if RAW.exists():
        for r in load(RAW)['conditions']:
            if r['metric']=='organizer tcpWER':
                add('Beyond DER' if r['profile'] not in ('single_stream','reference_activity') else 'ASR control','notsofar','test',r['profile'],r['metric'],r['rate'],'fraction',r['meetings'],'Frozen original Large-v3 words. Two devices per meeting. Reference activity is an oracle.',RAW)
    for r in rows:
        if not np.isfinite(r['value']):raise ValueError(r)
    pd.DataFrame(rows).to_csv(PERF,index=False)
    return rows


def draw_evaluation(config,matrix,metrics):
    r=Report('local_evaluation_report','Local evaluation of seven multi-speaker methods',stable_output=True)
    census=load(F/'local_census/summary.json')
    r.h('Evaluation population and reference coverage')
    r.table(['Corpus','Input','Reference and split'],[
        ['LibriCSS','7 channels, 16 kHz','6 development and 54 test recordings. Six acoustic conditions per parent. Clean playback stems have uncertain alignment.'],
        ['MCoRec','Central microphone, mono, 16 kHz','56 train and 25 development labeled recordings. The 67 test recordings have participant rosters.'],
        ['NOTSOFAR','Mono or ordered 7-channel device, 16 kHz','72 train, 36 development and 129 test meetings. The paired challenge comparison covers 80 meetings on two devices each.'],
        ['WOLF','8 synchronized central channels, 48 kHz','14 games. No verified speaker-time, ordered coordinates, split or aligned source reference. Spatial descriptors on 532 windows across all games.']
    ],[80,111,302])
    r.p(f"One frozen, locally trained decoupled TA model covered {census['turns']:,} reference utterances in {census['recordings']} recordings with valid speech-time supervision. {census['reused']} earlier predictions were reused; the remaining {census['new_inference']} recordings were decoded with the same weights. {census['excluded_outside_UEM']} labeled turns fell outside the available scoring region. The scoring manifest preserves the original split and leakage group.")
    r.h('Outcomes by corpus and evaluation role')
    perf=pd.read_csv(T/'local_failure_performance.csv')
    r.table(['Cohort','Role','Recordings','Turns','DER','JER','Count MAE'],[[v.dataset+' '+v.split,v.role,str(v.recordings),f'{v.turns:,}',f'{v.DER:.1%}',f'{v.mean_recording_JER:.1%}',f'{v.first_stop_MAE:.2f}'] for v in perf.itertuples()],[92,67,62,63,65,65,79])
    r.p('DER pools NIST speaker time at zero collar including overlaps. JER averages recordings. Count is the existence head’s first stop. Training and checkpoint-selection measurements are descriptive. Previously used test sets and the source-utterance reuse on LibriCSS limit independence.')
    for index,model in enumerate(config['models']):
        r.flow.append(PageBreak())
        r.h(model['name'])
        ax=model['readiness']
        r.table(['Verification dimension','Status and scope'],[
            [label, ax[key]] for label,key in [('Architecture and features','architecture'),('Trained checkpoint','checkpoint'),
            ('Real end-to-end inference','end_to_end'),('Local performance','local_performance'),
            ('Differences from paper','differences'),('Training feasibility','training_feasibility')]], [118,375])
        r.p('Training entry: '+(ax['training_entry'] or 'training-free')+'. Inference entry: '+ax['inference_entry']+'.')
        r.table(['Corpus','Local status','Evidence or constraint'],[[DATA_NAMES[row['dataset']],row['local_status'],row['evaluation_or_reason']] for row in matrix if row['model']==model['name']],[70,99,324])
        r.p('Implementation verification. '+load('results/logs/local_baseline_tests/summary.json')[model['id']]['result']+'. Method, tensor contracts and deviations are in docs/specs/'+model['id']+'.md.')
    r.flow.append(PageBreak());r.h('Local word error and inference cost')
    spat=load(M/'spatialnet_thousand_updates_libricss/all/summary.json')
    r.p(f"On {spat['utterances']:,} LibriCSS test utterances, raw WER was {spat['conditions']['all']['raw_WER']:.2%} and the intermediate SpatialNet Small WER was {spat['conditions']['all']['separated_WER']:.2%}. Total measured stage time was {spat['stage_seconds']:,.1f} s over {spat['source_seconds']:,.1f} s, RTF {spat['RTF']:.3f}. Output selection used the reference transcript. No final trained-model WER follows from this comparison.")
    if RAW.exists() and NSD.exists():
        n=load(RAW);rr=[v for v in n['conditions'] if v['metric']=='organizer tcpWER']
        r.p(f"NOTSOFAR native Large-v3 scoring covers {n['meetings']} meetings on {n['devices']} devices. The two recordings of a meeting share the reference. All conditions attribute the same decoded word timeline. Reference-activity attribution uses ground truth.")
        r.table(['Word assignment','Errors','Reference words','Organizer tcpWER'],[[v['profile'],f"{v['errors']:,}",f"{v['words']:,}",f"{v['rate']:.2%}"] for v in rr]+[[v['profile'],'see device CSV',f"{v['reference_words']:,}",f"{v['organizer_tcpWER']:.2%}"] for v in load(NSD)['profiles']],[137,103,123,130])
    else:r.p('The paired native Whisper full-cohort score is pending. Local measured metrics include the independently completed representative meeting.')
    if ARRAY.exists():
        a=load(ARRAY);r.h('ArrayDPS on a real NOTSOFAR overlap',2)
        r.p('Source count and four-second boundaries were supplied. Same-bandwidth raw speech and both separated outputs were decoded with the same frozen recognizer. Lexical results apply to this crop.')
        r.table(['Signal','Reference words','Word edits','cpWER'],[[k,str(v['cpwer']['length']),str(v['cpwer']['errors']),f"{v['cpwer']['errors']/v['cpwer']['length']:.2%}"] for k,v in a['outputs'].items()])
    r.p('The complete local metric table gives each metric’s unit, cohort size, scope and result path in results/tables/local_baseline_metrics.csv. The operator-level measurements and uncounted operations are itemized in results/tables/native_model_operation_counts.csv. Complete action FLOPs and acoustic hallucination labels are unavailable.')
    r.finish()


def draw_research():
    r=Report('local_research_observation_report','Failure, recovery and damage in multi-speaker recordings',stable_output=True)
    cards=load('docs/local_observation_questions.json')
    def question(i):
        r.p('Research question. '+cards[i-1]['research_question'])
    def implication(i):
        card=cards[i-1]
        r.table(['Method limitation','System design hypothesis'],[[card['existing_method_limit'],card['design_implication']]],[232,261])
    r.h('Experimental setup')
    r.p('The four local releases were audited at their native recording clocks. LibriCSS parent sessions and NOTSOFAR meetings define independent sampling units. Fully trained local diarizers, frozen released components and early supervised checkpoints are identified separately. Speaker assignments use maximum session overlap. A missed turn has less than 5% correctly attributed coverage; recovery requires at least 50%. Correct lexical content, detected activity and correctly attributed words are separate outcomes.')
    r.h('Failure characterization');question(1)
    a=load(F/'local_census/summary.json')
    r.p(f"All {a['turns']:,} evaluable reference utterances had a frozen TA prediction. All {a['recordings']} recording-level speaker-time decompositions were checked against NIST md-eval. MCoRec test and WOLF lack comparable timed references. The machine-readable strata also give failure rates by speaker count, instantaneous concurrency, first appearance and utterance length.")
    r.fig('local_closeout/local_failure_profile')
    r.p('Observation 1. On NOTSOFAR test, all 14 speaker-recordings in the 10–30 s bin were below 5% recall, versus 135/195 (69.2%) above 120 s. Yet zero-overlap utterances were missed 3,666/3,723 times (98.5%), versus 13,967/16,386 (85.2%) above 75% overlap. An overlap-only trigger would ignore a high-risk stratum. The comparison is conditional on a weak local checkpoint; speech level, identity coverage and airtime may covary. Exact-zero misses are also retained separately from low, positive recall.')
    implication(1)
    r.flow.append(PageBreak());r.h('Spatial feature effectiveness');question(2)
    p=load(M/'phasecoder_full_probe/summary.json');test={x['feature']:x for x in p['feature_summary'] if x['split']=='test'}
    comp=next(x for x in p['paired_complementarity'] if x['split']=='test');delta=comp['PhaseCoder_minus_IPD']
    r.p(f"Observation 2. On {comp['n']:,} paired identity probes, magnitude scored {test['magnitude']['mean']:.1%}, IPD {test['IPD']['mean']:.1%}, ILD {test['ILD']['mean']:.1%}, SCM {test['SCM']['mean']:.1%} and PhaseCoder {test['PhaseCoder']['mean']:.1%}. PhaseCoder minus IPD was {100*delta['mean']:+.2f} points (95% meeting-bootstrap interval {100*delta['ci_low']:+.2f} to {100*delta['ci_high']:+.2f}). Only PhaseCoder identified {comp['phase_only']} probes correctly and only IPD identified {comp['ipd_only']}. A cue may help individual probes even with similar overall accuracy.")
    r.fig('phasecoder_full_split_comparison')
    r.p('In a distinct LibriCSS processing experiment, fixed two-, four- and seven-channel configurations recovered 17, 124 and 150 of 301 initial turn misses; they damaged 2,672, 50 and 7 previously covered turns, respectively. These values depend on the particular subsets and statistical spatial processor. They do not isolate physical source angle. The identity probe uses oracle solo enrollment; local arrays lack verified per-target direction, so no DOA-error or angular-separation trend was estimated.')
    implication(2)
    r.flow.append(PageBreak());r.h('Model complementarity and identity alignment');question(3)
    lib=load(M/'libricss_joint_failure/summary.json');alignment=load(M/'libricss_joint_failure/estimated_alignment_summary.json')
    r.p(f"Observation 3. For the same {alignment['missed']} initially missed LibriCSS turns, re-matching every action to the reference gave an oracle union of {lib['union']} and best fixed coverage of {lib['best_fixed_count']}. Matching actions to the initial predicted identities gave {alignment['union']} versus {alignment['union']-alignment['gap']}. The second rule has no way to introduce a new speaker. An apparent scheduling gain can depend on ground-truth identity assignment.")
    r.fig('libricss_joint_activity_heatmap')
    d=load('results/recovery_oracle/notsofar_sc_array/summary.json')
    r.p(f"On {d['meetings']} NOTSOFAR meetings, fixed initial identities still allowed a union of {d['oracle']} versus {d['best_fixed']} for the best single action, for {d['missed']:,} misses. This is a {100*d['gap']/d['missed']:.2f}-point recall gap (meeting 95% interval {100*d['gap_recall_CI95'][0]:.2f}–{100*d['gap_recall_CI95'][1]:.2f}). The increment measures conditional headroom. Optimum action choices use reference turns after inference.")
    implication(3)
    r.flow.append(PageBreak());r.h('Costs and the size of the oracle gap');question(4)
    budget=load(M/'estimated_spatial_channels/budget_summary.json');half={x['policy']:x for x in budget['midbudget']}
    r.p('Observation 4. At the same half-budget ceiling, inspect the actual additional measured time, recovered turns and damage together. The oracle knows the outcomes and costs. The fixed-channel oracle can choose recording times, while keeping the channel subset fixed.')
    r.table(['Policy','Additional time (s)','Recovered / 301','Damaged'],[[label,f"{half[k]['charged_additional_seconds']:,.1f}",str(half[k]['recovered_activity']),str(half[k]['damage_utterances'])] for k,label in [('chronological_channel7','Chronological, 7 ch'),('low_margin_channel7','Low-margin, 7 ch'),('oracle_fixed_channel7','Oracle times, 7 ch'),('oracle_dynamic','Oracle times and subset'),('oracle_dynamic_no_damage','Oracle, zero observed damage')]])
    r.fig('estimated_spatial_channel_pareto')
    r.p('Changing the subset under optimal timing adds eight recoveries at this budget. At full budget the recording action oracle and turn union each cover 150 turns. The ceiling charges measured successful processing and selection; failed attempts, complete pipeline FLOPs and acquisition latency were unavailable. Absolute times are hardware- and implementation-dependent.')
    implication(4)
    r.flow.append(PageBreak());r.h('False recovery and damage risk');question(5)
    r.p(f"Observation 5. Applying the best fixed NOTSOFAR action recovered {d['best_fixed']} of {d['missed']:,} initial misses but lost coverage of {max(d['actions'],key=lambda z:z['recovered'])['damaged']:,} of {d['initially_covered']:,} initially covered turns. The action uses the second real array. Aggregate new detections alone would hide these losses.")
    audit=load(AUDIT/'summary.json')
    r.fig('local_closeout/notsofar_oracle_audit')
    r.table(['Action','Unique','Recovery','Damage','R minus D','Change in covered','False events'],[
        [a['action'].replace('_',' '),str(a['unique']),str(a['recovered']),str(a['damage']),str(a['severe_recovery_minus_damage']),
        str(a['net_all_covered']),str(b['unsupported_events'])] for a,b in zip(audit['actions'],audit['added_activity'],strict=True)
    ],[83,47,62,60,70,90,81])
    r.p(f"All {audit['turns']:,} unique turns share a baseline and speaker map. Of {audit['oracle']} recovered misses, {audit['recovered_by_two_or_more']} responded to multiple actions. The change in all covered turns includes transitions from the intermediate stratum. False events are newly added identity-activity intervals with zero time overlap for the assigned reference identity. They are counted in events, separately from reference turns. On exact integer time the oracle and best fixed action recover {audit['exact_clock_oracle']} and {audit['exact_clock_best_fixed']} turns. The headline uses the frozen floating-point decisions.")
    damage=load(F/'notsofar_separated_words/test/scores_first_pair/summary.json')
    rows=[v for v in damage['rows'] if v['action']=='enhanced' and v['collar_s']==0]
    r.p(f"In a separate, two-device example of early MCA separation and re-recognition, {sum(z['other_stream_same_word'] for z in rows):,} of {sum(z['all_insertions'] for z in rows):,} inserted words had a temporally overlapping identical token on another output stream. {sum(z['no_reference_speech'] for z in rows)} insertions fell in reference silence at zero tolerance. These diagnostics can overlap. They prioritize inspection of duplication and timing; neither proves that a sound was generated or that no physical speech occurred.")
    implication(5)
    r.flow.append(PageBreak());r.h('Research implications and limitations')
    r.fig(damage['figure'])
    r.p('Background. An activity model needs an identity inventory and evidence for each turn. A separator or a second microphone can expose evidence without supplying the identity needed to use it. Overlap alone was a poor indicator in the local TA case.')
    support=load(F/'notsofar_nsd_support/summary.json');stats={v['reason']:v for v in support['stats'] if v['condition']=='All'}
    r.p(f"Evidence for a candidate-generation stage. On the paired challenge devices, {stats['Unmapped identity']['turn_devices']:,} of {stats['Unmapped identity']['initially_missed']:,} initial misses had no matching identity and another {stats['No selected window']['turn_devices']:,} had an identity but no selected window. These are utterance-device counts. A refinement module limited to those windows cannot recover omitted candidates through frame classification alone.")
    r.p('Design hypothesis. Test new-speaker proposal and identity verification before adding a more complex scheduler. Evaluate a second array or cue when support is weak, then require acoustic and identity agreement before replacing an existing turn. Compare against the low-margin fixed-channel policy at equal measured cost. Require the verification stage to preserve existing words and reduce insertions on speakers already covered.')
    r.p('Alternative explanations include local training-domain mismatch, enrollment availability, device geometry, uncalibrated thresholds and re-use of previously studied sessions. The LibriCSS count is fixed at eight and its six acoustic variants share parent sessions. MCoRec rosters may include silent participants. The WOLF audio supports spatial statistics but has no validated local speech-time references. Local DOA accuracy, acoustic artifact ground truth and calibrated deployment-time recovery precision remain unmeasured.')
    r.finish()


def validate_figures():
    records=[]
    for name,code in FIGURES.items():
        base=Path('results/figures')/name
        sources=base.with_suffix('.csv') if '/' in name else T/(name+'.csv')
        images={k:base.with_suffix('.'+k) for k in ('pdf','svg','png')}
        with Image.open(images['png']) as image:
            if min(image.info['dpi'])<299.5:raise ValueError(images['png'])
        with pymupdf.open(images['pdf']) as pdf:
            if len(pdf)!=1 or not pdf[0].get_drawings():raise ValueError(images['pdf'])
        cap=base.with_suffix('.caption.txt')
        records.append(dict(figure=name,source=str(sources),generator=code,caption=str(cap),
            hashes={str(p):digest(p) for p in [*images.values(),cap,sources,Path(code)]}))
    save(O/'local_figure_index.json',records)


def korean_status(config,final):
    analysis=load(F/'local_census/analysis.json'); census=load(F/'local_census/summary.json')
    lines=['# 네 로컬 데이터셋의 Baseline 평가 및 연구 관찰','',
        '완료 기준은 방법 구현과 가중치, 지정 데이터에서의 실제 평가, 연구 질문 A–E의 실측 근거다. 원 실험표 전수 복제와 사전학습 반복은 이 프로젝트의 종료 조건에서 제외했다. 이 문서의 로컬 평가는 지정 데이터의 실제 녹음에 한정한다.','',
        '| 모델 | 구현과 로컬 평가 상태 | 모델별 결론·한계 |','|---|---|---|']
    for m in config['models']:
        lines.append(f"| [{m['name']}](../../baselines/{m['id']}/README.md) | {m['status_ko']} | {m['observation_ko']} |")
    lines+=['','## 실험 A–E','',
        f"- **A · 전수 실패 분석**. 기준 TA로 화자 구간 정답이 있는 {census['recordings']}녹음·{census['turns']:,}발화 전체를 채점했다. {census['reused']}개는 기존 추론을 재사용하고 {census['new_inference']}개는 같은 가중치로 추론했다. Train, 가중치 선택 Dev, 독립 Test를 구분했다. MCoRec 시험 67개의 명단 크기 평가와 WOLF 14게임의 무라벨 공간 통계는 별도 결과다. [470개 조건별 통계와 신뢰구간](../tables/local_failure_strata.csv) · [녹음별 근거](../failure_analysis/local_census/recordings.csv)",
        '- **B · 공간 정보**. NOTSOFAR 시험에서 IPD와 PhaseCoder의 동일 구간 식별 정확도는 53.21%와 52.52%였다. 두 조건 차이의 95% 구간은 −1.52~+0.18%p였다. LibriCSS의 301개 초기 누락 발화에서 2·4·7채널 고정 구성은 각각 17·124·150건을 복구했다. 화자 식별과 활동 복구의 분모를 구분했다. [특징 비교](../metrics/phasecoder_full_probe/summary.json) · [실제 채널별 복구](../metrics/estimated_spatial_channels/summary.json)',
        '- **C · Oracle**. LibriCSS에서 행동마다 정답으로 화자 ID를 다시 매칭하면 합집합 159건·최선 고정 150건이었다. 최초 예측 ID에 고정하면 두 값 모두 150건이었다. NOTSOFAR 80회의에서는 예측 ID 고정 후에도 780건·719건으로 61건 차이가 남았다. [LibriCSS](../metrics/libricss_joint_failure/estimated_alignment_summary.json) · [NOTSOFAR](../recovery_oracle/notsofar_sc_array/summary.json)',
        '- **D · 예산**. LibriCSS에서 약 1,522초의 한도 아래 저신뢰 녹음을 먼저 처리한 고정 7채널은 100건을 복구했다. 정답으로 처리할 녹음을 고르는 고정 7채널은 129건, 채널까지 고르는 동적 상한은 137건이었다. 평가한 단계의 실제 경과시간이며 완전한 서비스 지연·FLOPs는 미측정이다. [정책별 비용·훼손](../metrics/estimated_spatial_channels/budget_summary.json)',
        '- **E · 훼손**. NOTSOFAR 80회의에서 최선 고정 행동이 719건을 복구하면서 기존 포착 1,390건을 잃었다. 별도 대표 회의의 두 장치에서 분리 후 삽입 단어 2,808개 중 2,104개가 다른 스트림의 동시간대 동일 단어와 겹쳤다. 실제 중복과 음향 생성 여부는 별도 정답이 필요하다. [활동 훼손](../recovery_oracle/notsofar_sc_array/summary.json) · [삽입 단어의 시간·화자 대조](../failure_analysis/notsofar_separated_words/test/scores_first_pair/summary.json)',
        '', '## 설계 근거','',
        '최초 후보에 화자 ID가 없는 경우와, 이미 있는 ID가 잘못 배정된 경우에 서로 다른 처리가 필요하다는 가설을 제시한다. 새 화자 후보 추가와 ID 검증을 먼저 평가하고, 동일 예산의 고정 7채널 저신뢰 재처리를 기준으로 둔다. 검증 지표는 신규 복구·기존 정답 훼손·삽입 단어를 함께 사용한다. 개선 효과는 Ours의 독립 실험으로 확인해야 한다.',
        '', '## 범위 및 결과 파일','',
        '원본 파일은 수정하지 않았다. 구간 정답·채널 기하·화자별 위치·정합된 깨끗한 원음·질문 정답이 없는 셀은 원 단위 채점에서 제외했다. 부분 모델, 외부 음원, 정답 조건부 상한, 배포 가능한 정책을 구분했다.',
        '', '[로컬 평가 보고서 PDF](local_evaluation_report.pdf) · [연구 관찰 보고서 PDF](local_research_observation_report.pdf) · [7×4 평가 및 사유](../tables/local_baseline_dataset_status.csv) · [지표와 효율](../tables/local_baseline_metrics.csv) · [우선 Figure 및 원자료](local_figure_index.json) · [재실행 방법](../../docs/local_evaluation.md)']
    audit=load(AUDIT/'summary.json')
    lines+=['','[7개 모델별 다섯 가지 검증 항목 및 실제 학습 조건](../../docs/local_method_readiness_ko.md) · [추론·학습 진입점과 근거 파일 해시](../tables/local_model_readiness.csv)',
            '',f"동일 {audit['turns']:,}개 발화, 80회의의 정답과 활동 출력을 다시 매칭했다. 3개 행동의 고유 복구는 43·18·74건이고 645건이 두 가지 이상에서 복구됐다. 가장 많은 누락을 복구한 Rockfall NSD는 순복구 −671건, Plaza NSD는 +47건이었다. 정수 시간 경계에서 합집합·최선 고정은 {audit['exact_clock_oracle']}·{audit['exact_clock_best_fixed']}건이 된다. Rockfall NSD가 추가한 구간 중 3,296개는 그 화자의 정답 활동과 전혀 겹치지 않았다. [발화별 검산과 지표 정의](../recovery_oracle/notsofar_sc_array/reaudit/summary.json) · [복구·훼손 그림](../figures/local_closeout/notsofar_oracle_audit.pdf)"]
    if final:
        scores=load(NSD);arr=load(ARRAY);raw=load(RAW)
        lines+=['',f"공식 NOTSOFAR {raw['meetings']}회의·{raw['devices']}장치의 원 채널 전사와 전체 화자별 단어 채점을 완료했다. SC 및 SC→NSD 구성요소의 tcpWER은 "+' 및 '.join(f"{x['organizer_tcpWER']:.2%}" for x in sorted(scores['profiles'],key=lambda r:r['profile']!='spectral_clustering'))+'였다. [주최 측 ASR 채점](../metrics/notsofar_native_whisper/test/scores/summary.json) · [구성요소 채점](../metrics/notsofar_challenge_sc_nsd/test/scores/summary.json)',
            '', 'ArrayDPS의 실제 NOTSOFAR 대표 구간에서 원 채널과 분리 후 단어 편집 수는 각각 '+str(arr['outputs']['raw']['cpwer']['errors'])+'개, '+str(arr['outputs']['arraydps']['cpwer']['errors'])+'개였다. 동일한 8 kHz 대역폭, 정답 화자 수와 구간을 사용했다. [파형·전사·연산 시간](../metrics/arraydps_local_notsofar/summary.json)']
    else:lines+=['','진행 중인 항목은 NOTSOFAR 공식 80회의 ASR 전체 집계와 같은 기존 복구 평가에 등록한 ArrayDPS 실녹음 한 구간이다. 결과 파일이 나온 뒤 최종본에 반영한다.']
    (O/'reproduction_status_ko.md').write_text('\n'.join(lines)+'\n')


def verify_final_scores():
    from meeteval.wer.wer.cp import cp_word_error_rate

    native=load(RAW);precursor=load(NSD);case=load(ARRAY)
    raw_root=RAW.parent.parent;nsd_root=NSD.parent.parent
    source=load(raw_root/'inference_complete.json')
    if (native['meetings'],native['devices'],precursor['meetings'],precursor['devices'])!=(80,160,80,160):
        raise ValueError('Incomplete original local ASR population')
    if set(source['receipts'])!=set(precursor['receipts']) or set(native['scores'])!=set(source['receipts']):
        raise ValueError('ASR cohorts differ')
    per_device=pd.read_csv(RAW.parent/'device_scores.csv')
    per_nsd=pd.read_csv(NSD.parent/'device_metrics.csv')
    if digest(RAW.parent/'device_scores.csv')!=native['table_sha256'] or digest(NSD.parent/'device_metrics.csv')!=precursor['table_sha256']:
        raise ValueError('Changed aggregate inputs')
    if per_device.duplicated(['session','device','profile','metric']).any() or per_nsd.duplicated(['session','device','profile']).any():
        raise ValueError('Duplicate scored device or metric')
    for k,checksum in source['receipts'].items():
        folder=raw_root/k;second=nsd_root/k
        raw=load(folder/'complete.json')
        if digest(folder/'complete.json')!=checksum or digest(folder/'ctm.jsonl')!=raw['word_sha256']:
            raise ValueError('Changed source transcript '+k)
        if raw['input_sha256']!=load(second/'complete.json')['source_sha256']:
            raise ValueError('Different microphone '+k)
        for sub in (folder,second/'words'):
            timed=load(sub/'word_scores.json')
            if timed['hypothesis_sha256']!=raw['word_sha256']:raise ValueError('Different attributed words '+k)
            for file,h in timed['files'].items():
                if digest(sub/file)!=h:raise ValueError('Changed per-utterance ASR output '+k)
    if (per_device.groupby('session').device.nunique()!=2).any():raise ValueError('Missing paired device')
    for v in native['conditions']:
        g=per_device[(per_device.profile==v['profile'])&(per_device.metric==v['metric'])]
        if len(g)!=160 or g.errors.sum()!=v['errors'] or g.words.sum()!=v['words'] or not np.isclose(v['rate'],g.errors.sum()/g.words.sum()):
            raise ValueError('Incorrect raw word numerator or denominator')
    for v in precursor['profiles']:
        g=per_nsd[per_nsd.profile==v['profile']]
        if len(g)!=160 or g.organizer_words.sum()!=v['reference_words'] or not np.isclose(v['organizer_tcpWER'],g.organizer_errors.sum()/g.organizer_words.sum()):
            raise ValueError('Incorrect precursor score')
    ref=load(ARRAY.parent/'case.json')
    if digest(ARRAY.parent/'case.json')!=case['source_sha256'] or digest(ARRAY.parent/'separator/run.json')!=case['run_sha256']:
        raise ValueError('ArrayDPS source or sampler changed')
    for file,h in case['waveform_sha256'].items():
        if digest(ARRAY.parent/'separator'/file)!=h:raise ValueError('Changed separated waveform')
    for output in case['outputs'].values():
        independent=cp_word_error_rate(ref['reference'],output['hypotheses'])
        if (independent.errors,independent.length)!=(output['cpwer']['errors'],output['cpwer']['length']):
            raise ValueError('ASR output changed')
    result=dict(paired_devices=160,meetings=80,matched_native_waveform_and_decoded_word_checks=160,
        raw_word_metrics=len(native['conditions']),precursor_profiles=len(precursor['profiles']),
        arraydps_scored_outputs=len(case['outputs']),ASR_per_turn_records_verified=True)
    # A fixed segment can credit a missed turn only when its speaker has a single
    # fully represented lexical turn in that crop. In this case the mapping is
    # reference-assisted and exactness includes inserted words on that stream.
    sessions=read_jsonl('results/manifests/sessions.jsonl')
    sess=next(z for z in sessions if z['dataset']==ref['dataset'] and z['session']==ref['session'])
    turns=[u for u in sess['utterances'] if u['start']<ref['start']+ref['duration'] and u['end']>ref['start']]
    audited=[]
    for turn in turns:
        if turn['utterance_id'] not in ref['missed_turns']:continue
        if sum(v['speaker']==turn['speaker'] for v in turns)!=1:continue
        record=dict(utterance_id=turn['utterance_id'],speaker=turn['speaker'],reference=ref['reference'][turn['speaker']])
        for action,output in case['outputs'].items():
            assignment=dict(output['cpwer']['assignment'])
            words=output['hypotheses'].get(assignment.get(turn['speaker']),'')
            record[action]=dict(assigned_text=words,exact=(record['reference'].split()==words.split()))
        audited.append(record)
    result['arraydps_initially_missed_turns_with_unambiguous_reference']=audited
    save(O/'local_native_score_validation.json',result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--progress',action='store_true');args=parser.parse_args()
    final=all(p.is_file() for p in (RAW,NSD,ARRAY,TIMING))
    if not final and not args.progress:raise ValueError('Local scoring jobs are still running')
    config=load(CONFIG);matrix=model_tables(config);metrics=measured_metrics()
    validate_figures();draw_evaluation(config,matrix,metrics);draw_research();korean_status(config,final)
    counts=load(F/'local_census/summary.json')
    if (counts['recordings'],counts['turns'])!=(378,90922):raise ValueError('Incomplete A')
    results={}
    for name in ['local_evaluation_report','local_research_observation_report']:
        path=O/(name+'.pdf')
        with pymupdf.open(path) as pdf:
            words=[p.get_text().strip() for p in pdf]
            if not 3<=len(pdf)<=12 or any(len(w)<70 for w in words):raise ValueError((name,[len(w) for w in words]))
            results[name]=dict(pages=len(pdf),pdf_sha256=digest(path),md_sha256=digest(O/(name+'.md')))
    inputs=[CONFIG,TABLE,PERF,READINESS,AUDIT/'summary.json',Path('docs/local_method_readiness_ko.md'),O/'local_figure_index.json',F/'local_census/analysis.json',T/'local_failure_strata.csv',T/'local_failure_performance.csv',
        Path('results/logs/local_baseline_tests/summary.json'),F/'local_census/validation.json',Path('results/logs/local_scope_queue_review.json'),Path(__file__)]
    cards=load('docs/local_observation_questions.json')
    for card in cards:
        card['support_sha256']={p:digest(p) for p in card['supporting']}
    save(O/'local_observations.json',cards)
    inputs.extend([O/'local_observations.json',Path('docs/local_observation_questions.json')])
    inputs.extend(p for p in (RAW,NSD,ARRAY,TIMING) if p.is_file())
    if final:
        verify_final_scores()
        inputs.append(O/'local_native_score_validation.json')
    save(O/'local_closeout.json',dict(status='local_scope_closed_with_documented_weight_and_annotation_limits' if final else 'local_scores_in_progress',
        reporting_axes=['architecture','trained checkpoint','real end-to-end inference','local performance','method differences and training feasibility','observations'],datasets=config['datasets'],models=7,dataset_model_cells=len(matrix),
        selected_figures=len(FIGURES),A_recordings=counts['recordings'],A_turns=counts['turns'],sources={str(p):digest(p) for p in inputs},reports=results))
    if final:
        save(Path('results/logs/local_scope_complete.json'),dict(local_closeout_sha256=digest(O/'local_closeout.json'),datasets=4,models=7,cells=len(matrix),A_turns=counts['turns']))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
