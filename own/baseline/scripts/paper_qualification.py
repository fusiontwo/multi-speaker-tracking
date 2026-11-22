"""Generate the final six-model comparison tables, figures and versioned reports."""
import csv
from hashlib import sha256
import json
from pathlib import Path

from evaluation.io import digest
from experiments import paper_mca_scores, paper_qualification_figures
from scripts.reports import Report
from scripts.serial_experiments import save

M=Path('results/metrics')
Q=M/'paper_qualification'
T=Path('results/tables')
O=Path('results/observations')
B=M/'baseline_qualification'
CMD_GPU=""".venv-gpu/bin/python -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("MODULE",run_name="__main__")'"""


def read(path):
    return json.loads(Path(path).read_text())


def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pc(x):
    return f'{100*x:.2f}%'


def spatial_table():
    rows=[]
    score_hash=digest('experiments/paper_spatial_scores.py')
    for split in ('dev','test'):
        complete=read(Q/'spatialnet'/('dev_frozen.json' if split=='dev' else 'test_complete.json'))
        path=Q/'spatialnet'/split/'scores.json'
        if complete['summary']!=digest(path) or complete['plan']!=digest(Q/'spatialnet/plan.json'):
            raise ValueError('Changed score or freeze')
        for p,h in complete['files'].items():
            if digest(p)!=h:raise ValueError(p)
        d=read(path)
        if d['ledger_sha256']!=digest(path.parent/'paired.jsonl') or d['score_code_sha256']!=score_hash:
            raise ValueError('Changed spatial ledger or scorer')
        for cohort,stats in d['cohorts'].items():
            for arm,item in stats['metrics'].items():
                low,high=item.get('WER_CI95',[None,None])
                ga,gb=stats['paired_raw_gain_CI95'].get(arm,[None,None])
                rows.append(dict(split=split,cohort=cohort,arm=arm,parents=len(stats['parents']),recordings=stats['recordings'],
                    utterances=stats['utterances'],words=stats['words'],I=item['I'],D=item['D'],S=item['S'],WER=item['WER'],
                    WER_CI95_low=low,WER_CI95_high=high,paired_gain_vs_raw_CI95_low=ga,paired_gain_vs_raw_CI95_high=gb))
    table(T/'paper_spatialnet_wer.csv',rows)
    return rows


def grade_table(spatial,mca):
    sm={r['arm']:r for r in spatial if r['split']=='test' and r['cohort']=='release'}
    mc=mca['fresh']
    cfgs=[
        ('SpatialNet-Small','A','ASR on seven-channel LibriCSS release excerpts with supplied boundaries',
         M/'spatialnet_full_source_recovery/epoch_001.pt', M/'spatialnet_full_source_recovery/epoch_001.json',
         f"4,479 utterances across nine test parents. Raw {pc(sm['raw']['WER'])}; 10k energy {pc(sm['10000_energy']['WER'])}; transcript oracle {pc(sm['10000_oracle']['WER'])}.",
         'Official narrow-/cross-band architecture and local supervised Small training. One epoch, no ten-epoch checkpoint average. Task-specific room and diffuse-transition settings were unpublished. Local stream stitching and maximum-energy selection with release boundaries.',
         CMD_GPU.replace('MODULE','experiments.spatialnet_paper_streams'),Q/'spatialnet/test/scores.json'),
        ('MCA-DCF-DS (local MC branch)','A','NOTSOFAR full-meeting ASR on a single seven-channel array with estimated speaker tracks',
         B/'mca_spatial_repair/selected.pt',B/'mca_spatial_repair/summary.json',
         f"Four additional independent meetings, {mc['words']:,} words. Pooled tcpWER {pc(mc['raw']['pooled'])} raw, {pc(mc['separated']['pooled'])} separated.",
         'Locally supervised four-speaker plus noise separator. Reference-channel NSD, predecessor SC initialization. No independent author RTM teacher, all-channel NSD posterior fusion or final per-session adaptation in this scored branch.',
         '.venv/bin/python -m experiments.mca_paper_cohort freeze && .venv-gpu/bin/python -m experiments.mca_paper_cohort run && .venv/bin/python -m experiments.paper_mca_scores',
         Q/'mca/scores.json'),
        ('PATSE','B','Direction-conditioned target extraction on measured static-array recordings',
         B/'patse/room_71.pt',B/'patse/summary.json',
         'LOCATA evaluation, 13 recordings and 39 targets. Raw eSTOI 0.183, local output 0.252, paired gain +0.069 (95% recording interval +0.058 to +0.081).',
         'Local TIGER/MCFF, DOA encoder and conditioner reconstruction. 2,152 updates over 71 training rooms. Measured oracle direction and fixed reference delay. Author weights and verified per-target DOA in the four primary corpora unavailable.',
         '.venv-gpu/bin/python -m experiments.qualify_patse_room',B/'patse/summary.json'),
        ('PhaseCoder','B','Spatial feature comparison under a shared geometry and enrollment protocol',
         Path('vendor/phasecoder/checkpoints/v1'),Path('results/logs/phasecoder_smoke.json'),
         'NOTSOFAR held-out identity transfer, 12,778 probes / 129 meetings. PhaseCoder 52.52%, IPD 53.21%.',
         'Official JAX model and 95 weight leaves, compatible OCDBT restore. Nominal array geometry and oracle solo enrollment for this transfer task. Physical angle/distance error needs coordinate labels; independent registered localization checks are archived separately.',
         '.venv-phasecoder/bin/python -m experiments.phasecoder_probe --config configs/phasecoder_probe_all_test.json --output results/metrics/phasecoder_probe_all_test && .venv/bin/python -m experiments.phasecoder_full_analysis',
         M/'phasecoder_full_probe/summary.json'),
        ('ArrayDPS','B','Conditional blind-RIR separation on specified excerpts with supplied source count',
         Path('checkpoints/arraydps/model_ckpt.pt'),M/'arraydps_local_notsofar/separator/run.json',
         'NOTSOFAR four-second two-speaker excerpt, 20 words. Raw cpWER 50%, separated 95%. Ten LibriCSS dev excerpts, 228 words, one parent: raw 74.56%, five-sample mixture-ML 81.14%.',
         'Official diffusion EMA, blind RIR inference and 400-step posterior sampler. Released-code parameter profile. Source count and crop provided; sample size and oracle inputs limit independent whole-meeting comparisons.',
         '.venv-gpu/bin/python -m baselines.arraydps.run --dataset notsofar --session MTG_32000 --recording mc_plaza_0 --start 24 --duration 4 --channels 0 1 2 --speakers 2 --speaker-count-source oracle --recipe official_code --output /tmp/paper-arraydps-replay',
         M/'arraydps_local_notsofar/summary.json'),
        ('Beyond DER (local TA)','C','Exploratory diarization/counting sensitivity at a named operating point',
         Path('checkpoints/beyond_der_local_baseline/averaged.pt'),B/'beyond_der/inference_profile.json',
         'NOTSOFAR release test, 129 meetings / 29,777 turns. Local DER 67.83%: miss 16.79, false alarm 16.16, confusion 34.88 percentage points.',
         'TA/EDA and loss variants reconstructed. This score uses local TA with Dev-calibrated activity 0.25, existence 0.50. No paper 80k-hour simulation pretraining. The test inputs had already informed investigation of the 95.35% result, limiting a confirmatory claim.',
         '.venv/bin/python -m experiments.qualify_beyond_activity --device cpu',B/'beyond_der/summary.json')]
    rows=[]
    for model,grade,task,weight,receipt,measured,limit,cmd,evidence in cfgs:
        if weight.is_dir():
            h=sha256()
            for p in sorted(weight.rglob('*')):
                if p.is_file():
                    h.update(str(p.relative_to(weight)).encode())
                    h.update(p.read_bytes())
            fingerprint=h.hexdigest()
            expected=read(receipt)['checkpoint_tree_sha256']
        else:
            fingerprint=digest(weight)
            expected=read(receipt)['checkpoint_sha256']
        if fingerprint!=expected:raise ValueError(f'Checkpoint changed: {model}')
        rows.append(dict(model=model,grade=grade,comparable_task=task,real_e2e='yes, within the named task',
                         checkpoint=str(weight),checkpoint_sha256=fingerprint,actual_evaluation=measured,
                         paper_difference_and_limit=limit,reproduce_from_project_root=cmd,evidence=str(evidence),evidence_sha256=digest(evidence)))
    table(T/'paper_baseline_qualification.csv',rows)
    return rows


def observations():
    audit=read(B/'mca_lineage/observations.json')
    for card in audit['cards']:
        if card['consumes_failed_four_stream'] or any(digest(f)!=h for f,h in card['source_files'].items()):
            raise ValueError('Changed A–E evidence')
    info=[
        ('A','Activity versus identity','NOTSOFAR, 129 meetings and 29,777 turns. At .50 the local TA missed any activity on 20,030 turns. At Dev-selected .25 this fell to 104. Correct-speaker misses remained on 11,570 turns.','Activity calibration and attribution cause distinct failures. The original prior is missing. Historical low-activity and overlap strata describe the original operating point.','results/metrics/baseline_qualification/beyond_der/summary.json'),
        ('B','Spatial cue complementarity','With a shared enrollment protocol on 12,778 NOTSOFAR probes, PhaseCoder alone was right on 793 and IPD alone on 881. The accuracy difference was -0.69 pp (paired 95% interval -1.52 to +0.18).','Enrolled closed-set identity probe with nominal geometry. The scores do not measure acoustic separation or physical localization on these recordings.','results/metrics/phasecoder_full_probe/summary.json'),
        ('C','Per-turn recovery upper bound','Across 80 NOTSOFAR meetings, three actions recovered 780 of 10,268 initial severe misses jointly, versus 719 for the strongest fixed action. The 61-turn gap is 0.59 pp of initial misses (95% interval 0.40 to 0.83).','The action set changes physical array or diarization stage. It does not isolate within-array channel selection. Actions share many successes; the per-turn choice uses test labels.','results/recovery_oracle/notsofar_sc_array/summary.json'),
        ('D','Recovery at equal measured budget','Across 54 LibriCSS recordings at a 1,522 s budget, low-margin seven-channel processing recovered 100 turns. Optimal timing on that subset recovered 129; oracle joint timing/subset choice recovered 137.','This is a different pipeline from MCA ASR. The ceiling includes only the measured processing components. There is no full-system FLOP, latency or deployed scheduler conclusion.','results/metrics/estimated_spatial_channels/budget_summary.json'),
        ('E','Damage and word duplication','In the same 19,331 NOTSOFAR turns as C, the fixed action with 719 recoveries damaged 1,390 previously covered turns, a net -671 under the historical coverage rule.','The initial severely missed and previously covered populations have different denominators. Word-level duplicate-pair candidates in the new MCA audit are a separate endpoint. Historical three-stream replay and repaired four-stream recognition have separate provenance.','results/recovery_oracle/notsofar_sc_array/summary.json')]
    rows=[dict(experiment=a,question=b,evidence=c,limitation=d,source=e) for a,b,c,d,e in info]
    table(T/'paper_observation_scope.csv',rows)
    return rows


def reports(grades,spatial,meetings,cohorts,cards):
    from reportlab.platypus import PageBreak
    sdev=read(Q/'spatialnet/dev/scores.json')['cohorts']['release']
    test=read(Q/'spatialnet/test/scores.json')['cohorts']
    st=test['release']
    fresh=cohorts['fresh']
    sm=st['metrics']
    def br(r): r.flow.append(PageBreak())
    e=Report('paper_qualification_evaluation_report','Six baselines for quantitative comparison',stable_output=True)
    e.p('Qualification is specific to the input information, task and evaluation population. The main comparisons use two locally trained systems and different recognition tasks. The previous evaluation reports retain the training, engineering and exploratory evidence.')
    e.table(['Grade','Method','Eligible comparison / empirical result'],[[x['grade'],x['model'],x['actual_evaluation']] for x in grades],[36,110,347])
    e.p('A requires verified weights, real end-to-end inference and a held-out comparison for the named task. B denotes a usable conditional extraction, separation or feature comparison. C identifies a local reproduction whose author-level or confirmatory interpretation is unresolved.')
    e.p('The complete machine-readable table identifies the exact weight file and SHA-256, source differences, task, evidence and replay command for each model. See results/tables/paper_baseline_qualification.csv. Results/tables/active_baseline_datasets.csv records eligibility on LibriCSS, MCoRec, NOTSOFAR and WOLF. MCoRec test provides rosters and WOLF lacks verified speaker-time labels; these sets cannot supply the same scored endpoints.')
    br(e)
    e.h('SpatialNet on LibriCSS release excerpts')
    e.p('Seven synchronized channels enter the official Small architecture. Within each provided excerpt, the maximum total squared waveform energy fixes the selected stream. A tie chooses slot zero. This decision precedes ASR and has access only to the two separated waveforms. For the oracle audit both streams are independently recognized and the lower edit distance determines the output. The raw comparator is channel zero.')
    e.p('The original BLSTM/Kaldi decoder uses LM weight 15 and word insertion penalty 0.5, fixed on raw development. Source and asset hashes are retained for every batch. The split uses session0 for development (six recordings; 10,798 words) and sessions1–9 for test (54 recordings; 96,585 words), with no recording or parent overlap. Known excerpt boundaries are provided in every arm.')
    names={'raw':'Raw ch0','2100_energy':'2,100 · energy','2100_oracle':'2,100 · oracle','10000_energy':'10,000 · energy','10000_oracle':'10,000 · oracle'}
    e.table(['System','Dev WER','Test WER','Test I','Test D','Test S'],
            [[names[k],pc(sdev['metrics'][k]['WER']),pc(v['WER']),str(v['I']),str(v['D']),str(v['S'])] for k,v in sm.items()],[141,73,73,66,66,74])
    e.fig('paper_qualification/spatialnet_selection')
    gap=100*(sm['10000_energy']['WER']-sm['10000_oracle']['WER'])
    e.p(f'The first-epoch transcript-assisted advantage on test is {gap:.2f} percentage points over the fixed energy decision. The historical first-epoch development oracle was 19.43% using a CUDA acoustic recognizer. Here both checkpoints use CUDA separation and the same CPU recognizer as the raw control, yielding {pc(sdev["metrics"]["10000_oracle"]["WER"])} for the development oracle. The aggregate difference does not isolate a single numerical cause. Reference edits are recomputed per utterance and both complete hypotheses are archived.')
    br(e)
    e.h('Recording independence and source reuse')
    e.p('The release replays some LibriSpeech utterances across recording splits. The source audit found 430 shared source IDs. The primary table preserves the official test population. Two prespecified sensitivity analyses exclude all Dev-repeated source IDs, then also exclude the 216 previously inspected 2,100-update test excerpts. The entire test split was historically scored with raw and 1,000-update weights. This is session-held-out evaluation under a frozen rule; the corpus is familiar to the project.')
    e.table(['Test population','Excerpts','Words','Raw','10k energy','10k oracle'],[[label,str(test[k]['utterances']),f"{test[k]['words']:,}",pc(test[k]['metrics']['raw']['WER']),pc(test[k]['metrics']['10000_energy']['WER']),pc(test[k]['metrics']['10000_oracle']['WER'])] for k,label in [('release','Release'),('source_disjoint','Unseen source IDs'),('source_disjoint_outside_216','Unseen IDs outside earlier 216')]], [152,54,71,64,76,76])
    ci=st['paired_raw_gain_CI95']['10000_energy']
    e.p(f"Raw minus 10k energy is {100*(sm['raw']['WER']-sm['10000_energy']['WER']):.2f} percentage points on test. The paired 95% nine-parent bootstrap interval is {100*ci[0]:.2f} to {100*ci[1]:.2f}. Replayed material can correlate parents. A development interval across parents cannot be estimated with one parent.")
    e.p('Development and test I/D/S, all three test populations and cluster intervals are in results/tables/paper_spatialnet_wer.csv. Signed sample decisions and both stream transcripts are in results/metrics/paper_qualification/spatialnet/{dev,test}/ under the corresponding update count. The paired ledgers retain parent, recording, source ID, word count and edits. One local training epoch is qualified; full author training and continuous conversation transcription are outside this result.')
    br(e)
    e.h('MCA on NOTSOFAR meetings')
    e.p('A single local four-speaker-plus-noise checkpoint, estimated enrollment and activity threshold 0.50 feed the predecessor RTTM crop writer. Both arms use identical output speaker IDs and sample bounds, at least 0.20 s, one physical seven-channel array per meeting, organizer Whisper Large-v3, CHiME normalization and five-second tcpWER collar. Reference transcripts and speaker labels enter only the scoring and retrospective error audit.')
    e.table(['Meeting','Role','Words','Crops','Raw','Separated','Gain (pp)'],[[r['session'],r['role'].replace('_',' '),r['ref_words'],r['crops'],pc(float(r['raw_tcpWER'])),pc(float(r['separated_tcpWER'])),f"{float(r['gain_pp']):+.2f}"] for r in meetings],[78,100,58,52,65,75,65])
    e.fig('paper_qualification/mca_meetings')
    e.p('MTG_32000 was used for debugging despite its release-test label. MTG_30932 is release development. MTG_32264 was frozen in the prior round. Four subsequent meetings were registered by the next four hashes in the same untouched eligible ranking. No replacement, retuning or reference RTTM was used. All additional arrays are mc_plaza_0. This pool concerns local MCA development and selection; other methods previously processed some test audio.')
    br(e)
    e.h('Meeting error accounting')
    e.table(['Independent cohort','Meetings','Words','Raw pooled','Sep. pooled','Raw macro','Sep. macro'],[[k,str(cohorts[n]['meetings']),f"{cohorts[n]['words']:,}",pc(cohorts[n]['raw']['pooled']),pc(cohorts[n]['separated']['pooled']),pc(cohorts[n]['raw']['macro']),pc(cohorts[n]['separated']['macro'])] for n,k in [('earlier','Earlier'),('fresh','Additional'),('all_independent','Combined')]], [89,52,61,75,75,69,72])
    e.table(['Four new meetings','Insertions','Deletions','Substitutions','Duplicate pairs','Insertions in pairs'],[[a,str(fresh[a]['insertions']),str(fresh[a]['deletions']),str(fresh[a]['substitutions']),str(fresh[a]['duplicate_pairs']),str(fresh[a]['insertions_in_duplicate_pairs'])] for a in ('raw','separated')],[106,68,66,82,81,90])
    e.p(f"Separation improved tcpWER in {fresh['improved']}/4 new meetings. The pooled gain was {fresh['pooled_gain_pp']:+.2f} percentage points, with a descriptive paired meeting-bootstrap interval of {fresh['paired_gain_CI95_pp'][0]:.2f} to {fresh['paired_gain_CI95_pp'][1]:.2f}. Individual separated tcpWER ranged from {pc(fresh['separated']['minimum'])} to {pc(fresh['separated']['maximum'])}. Four meetings provide limited information about corpus-wide variation.")
    e.p(f"Of {fresh['ref_speakers']} reference meeting-speakers, {fresh['unenrolled_speakers']} lacked a matched estimated track under whole-meeting maximum-overlap assignment. Speakers with zero correctly aligned ASR words numbered {fresh['raw']['speakers_no_correct_word']} for raw and {fresh['separated']['speakers_no_correct_word']} for separated audio. A duplicate candidate is two equal normalized word tokens on different outputs with overlapping timestamps. An insertion can participate in multiple pairs. The table counts participating insertion tokens only once.")
    e.p('The historical 230.05% tcpWER arose when an unsupervised noise head won the maximum-mask competition and every speech stream took the same mask floor. This fault score is excluded. The repaired branch preserves SC initialization and enrollment semantics and uses native noise labels. It passed fixed-target one-, two- and four-speaker tests. Its local training used 12 train and 12 development windows and 240 updates. Official final MC weights, published all-channel NSD fusion and independent RTM-teacher adaptation are absent from this evaluated branch.')
    br(e)
    e.h('Conditional components and limited reproduction')
    for x in grades[2:]:
        e.h(x['model'],2)
        e.p(x['actual_evaluation']+' '+x['paper_difference_and_limit'])
    e.p('Beyond DER’s full-meeting identity mapping was applied consistently. A direct review of 24 waveform/timeline windows found 11 empty activity predictions at 0.50 and zero at 0.25. The largest clock discrepancy was 2.625 ms. Calibration accounts for much of the activity miss; identity confusion accounts for 34.88 points at the chosen threshold. These findings describe the trained local TA.')
    e.p('ArrayDPS additional acoustic evidence includes 13 source images from five simulated NOTSOFAR development crops and static LOCATA. On 13 LOCATA evaluation recordings (39 targets), eSTOI was 0.183 raw and 0.101 separated.')
    e.p('In the earlier registered RSL2019 single-target evaluation, the official PhaseCoder four-microphone input reached 9,107/12,220 within 10 degrees across 80 recordings. On the registered first-eight-channel LOCATA evaluation with the official Colab decoder, none of the 236 task-1 or 275 task-2 active frames met the 10-degree criterion. The geometry, signal level, frame definition and source association limit comparisons across those conditions. See results/metrics/phasecoder_rsl_test/channel_subsets/scores/summary.json and results/metrics/phasecoder_locata/analysis/summary.json.')
    e.p('Replay and integrity materials are in docs/paper_baseline_qualification.md, results/tables/paper_baseline_qualification.csv, results/metrics/paper_qualification/ and results/logs/paper_qualification_delivery.json. All six systems have trained weights and actual inference under the conditions recorded there.')
    e.finish()

    r=Report('paper_qualification_research_observation_report','Research observations under qualified comparisons',stable_output=True)
    r.p('Each observation is restricted to its measured population, identity rule, available conditioning and cost accounting. The two updated ASR tests use different tasks and do not establish a cross-model ranking.')
    r.h('Output selection changes the SpatialNet comparison')
    r.p(f"On {st['utterances']:,} LibriCSS test excerpts with provided boundaries, raw WER was {pc(sm['raw']['WER'])}. At 10,000 updates a waveform-only energy rule yielded {pc(sm['10000_energy']['WER'])} and the transcript-assisted choice yielded {pc(sm['10000_oracle']['WER'])}. The {gap:.2f}-point difference measures selection headroom for the same two outputs.")
    r.p('The energy rule commits before transcription. The oracle can select the target transcript even on a weak or interfering output. Their difference includes recognition errors, target ambiguity and separation quality. Interpreting it as causal evidence for any deployable routing method would require another independently evaluated policy.')
    r.fig('paper_qualification/spatialnet_selection')
    r.p('Evidence: results/tables/paper_spatialnet_wer.csv and the paired utterance ledgers. The official sessions overlap in replayed source content. Source-disjoint sensitivity is reported separately in the evaluation report.')
    br(r)
    r.h('What estimated-RTTM separation changes')
    r.p(f"Across four additional preselected NOTSOFAR meetings ({fresh['crops']} shared crops, {fresh['words']:,} words), pooled tcpWER moved from {pc(fresh['raw']['pooled'])} to {pc(fresh['separated']['pooled'])}. Insertions changed from {fresh['raw']['insertions']} to {fresh['separated']['insertions']}, deletions from {fresh['raw']['deletions']} to {fresh['separated']['deletions']} and substitutions from {fresh['raw']['substitutions']} to {fresh['separated']['substitutions']}.")
    r.p(f"Duplicate candidates changed from {fresh['raw']['duplicate_pairs']} to {fresh['separated']['duplicate_pairs']} pairs. The unaltered enrollment omitted {fresh['unenrolled_speakers']}/{fresh['ref_speakers']} meeting-speakers. Changing the waveform leaves the enrollment and crop boundaries fixed, so any word improvement is conditional on the available tracks and time spans.")
    r.fig('paper_qualification/mca_meetings')
    r.p('Evidence: results/tables/paper_mca_meetings.csv and each meeting’s rttm_asr/error_audit.json. Duplicate pairs can include natural simultaneous repetitions. Without clean reference images on these meetings, word edits cannot fully identify residual acoustic leakage or reverberation.')
    br(r)
    r.h('Verification scope of experiments A–E')
    for x in cards:
        r.h(x['experiment']+' · '+x['question'],2)
        r.p(x['evidence']+' '+x['limitation'])
        r.p('Evidence file: '+x['source'])
    r.p('The existing lineage audit links five experiment cards to input hashes and archived figures. None consumes the defective four-identical-waveform run. The repaired MCA comparison updates meeting recognition evidence only. Existing source data and scores are preserved.')
    r.p('Machine-readable evidence: results/tables/paper_observation_scope.csv and results/metrics/baseline_qualification/mca_lineage/observations.json. The earlier Research Observation Report contains the underlying stratifications and associated figures.')
    r.finish()


def main():
    paper_mca_scores.main()
    spatial=spatial_table()
    cohorts=read(Q/'mca/scores.json')['cohorts']
    grades=grade_table(spatial,cohorts)
    cards=observations()
    with paper_mca_scores.TABLE.open() as f:
        meetings=list(csv.DictReader(f))
    paper_qualification_figures.spatial()
    paper_qualification_figures.mca()
    reports(grades,spatial,meetings,cohorts,cards)
    tables=[T/name for name in ('paper_baseline_qualification.csv','paper_mca_meetings.csv','paper_spatialnet_wer.csv','paper_observation_scope.csv')]
    products=[*tables,*sorted((Path('results/figures/paper_qualification')).glob('*')),
              *sorted(O.glob('paper_qualification_*report.*')),Q/'mca/scores.json',Q/'mca/cohort.json',
              Q/'mca/exposure_audit.json',
              Q/'spatialnet/plan.json',Q/'spatialnet/dev_frozen.json',Q/'spatialnet/test_complete.json',
              Q/'spatialnet/dev/paired.jsonl',Q/'spatialnet/test/paired.jsonl',Q/'spatialnet/dev/scores.json',Q/'spatialnet/test/scores.json',
              Path('docs/paper_baseline_qualification.md'),Path('results/logs/paper_disk_preflight.json'),
              Path('results/logs/paper_qualification_environment.json')]
    snapshot=Path('results/logs/paper_qualification_source.json')
    if snapshot.is_file():
        from scripts.paper_source_receipt import main as verify_snapshot
        verify_snapshot()
        products.append(snapshot)
    save(Path('results/logs/paper_qualification_delivery.json'),dict(files={str(p):digest(p) for p in products},
         code={str(p):digest(p) for p in map(Path,['experiments/mca_paper_cohort.py','experiments/paper_mca_scores.py',
             'experiments/spatialnet_paper_streams.py','experiments/paper_spatial_scores.py','experiments/paper_qualification_figures.py',
             'experiments/spatialnet_paper_batch_worker.py','scripts/paper_source_receipt.py',
             'scripts/paper_qualification.py','tests/test_paper_qualification.py'])},
         checkpoint_hashes={x['model']:x['checkpoint_sha256'] for x in grades},historical_report_hashes={str(p):digest(p) for p in sorted(O.glob('active_*report.*'))}))


if __name__=='__main__':
    main()
