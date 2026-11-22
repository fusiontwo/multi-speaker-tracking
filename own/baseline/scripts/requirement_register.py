"""Export the requested evidence, qualifications and outstanding work at the current snapshot."""
import csv
import json
from pathlib import Path
from evaluation.io import digest

OUT=Path('results/tables/requirement_evidence.csv')
M=Path('results/metrics')
BASE=['patse','mca_dcf_ds','beyond_der','phasecoder','raise','arraydps','spatialnet']


def main():
    from scripts.model_experiment_coverage import main as coverage
    coverage()
    rows=[]
    def add(key,scope,status,artifact,limit):
        path=Path(artifact)
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(dict(requirement=key,evaluation_scope=scope,verified_status=status,
                         artifact=str(path),sha256=digest(path),outstanding_or_boundary=limit))
    for name in BASE:
        add('1, 3.1–3.4 '+name,'Article, equations, tensor contracts and implementation choices','documented',
            f'docs/specs/{name}.md','Unpublished details and predecessor versus author implementation are identified in each specification.')
        add('3.5, 5 '+name,'Baseline-specific verification and native experiment status','partial original reproduction',
            f'baselines/{name}/status.json','See paper-specific missing assets, weights, training and evaluation. A local result is scoped to its recipe.')
        add('3.6 '+name,'Independent invocation and settings','provided',f'baselines/{name}/README.md','Run-specific inputs and hashes are recorded separately.')
    add('2.1','Four supplied dataset layouts, channel counts, annotation and split','audited','docs/datasets.md','Roster membership and activity are separate. A missing reference stays unknown.')
    if (M/'mca_reconstructed_teacher_corpus/completion.json').exists():
        add('3.4 MCA teacher supervision','Original single-speaker regions from 72 train and 36 development meetings, physical arrays and native frontend','measured',M/'mca_reconstructed_teacher_corpus/completion.json','The author teacher training inventory and settings remain unpublished.')
    if (M/'mca_reconstructed_teacher/completion.json').exists():
        add('3.4 MCA teacher training','Full local training budget, held-out teacher selection','executed',M/'mca_reconstructed_teacher/completion.json','Independent local optimization shares the original SC initialization with the student.')
    wearers=Path('data_external/notsofar_close_talk/inventory.json')
    if wearers.is_file():
        add('2.1 close-talk source identity','Native timestamped wearer map from all 237 original meeting transcripts','publisher verified',wearers,'Independent personal microphones contain room bleed. Use held-out microphones only for offline scoring and analysis.')
    for cohort in ['dev/scores','test/scores_first_pair']:
        study=Path('results/failure_analysis/notsofar_wearer_reference')/cohort/'summary.json'
        if study.is_file():
            add('4.2E physical wearer reference '+cohort,'Same-token acoustic association on raw and beamformed signals with a time-displaced control','measured',study,'Oracle utterance identity and wearable microphone streams for analysis only. Token reuse across devices and transcription errors limit interpretation.')
    tests=Path('results/logs/baseline_entrypoints_joint_original/completion.json')
    if tests.is_file():add('3.5 seven independent test scripts','Native test invocation and per-baseline transcripts after the joint training and acoustic analysis changes','verified',tests,'The independent engineering checks do not score the original benchmarks.')
    joint=M/'mca_joint_original_crops/summary.json'
    if joint.is_file():add('3.4 joint MCA objective','Published weighted BCE plus ratio-mask MAE, both NSD and full Conformer parameters optimized on original training crops','trained and measured on registered subset',joint,'Three-second branch, oracle enrollment, limited train/dev windows and warm-start reconstruction. Full original training data and model remain outstanding.')
    near=Path('data_external/mca_near_field')
    for name,scope in [('schedule.json','Published room schedules and original sample-accurate train sources'),('native_audio.json','Full original microphone integrity and extracted waveform identities')]:
        if (near/name).is_file():add('3.4 NF-Sim '+name,scope,'verified source preparation',near/name,'The cited laboratory’s exact historical manifests are unavailable. Reused corpus hours and rendered hours have separate receipts.')
    nf=M/'mca_near_field/first_room.json'
    if nf.is_file():add('3.4 NF-Sim native seven-channel render','Original USTC renderer, original RIR implementation, seven-channel mixture and individual speaker early images','waveform verified',nf,'This is independently reconstructed training material. Waveform generation and network optimization are separate.')
    long=M/'mca_joint_long_context/source_evaluation.json'
    if long.is_file():add('3.4, 4.2B MCA 3 s versus 12.8 s training','Native joint model on both published window lengths with paired held-out source images','measured',long,'The 12.8-second branch receives more supervised samples per update. Original author checkpoints and full training-corpus results remain outstanding.')
    inventory=Path('data_external/mca_joint_context/inventory/summary.json')
    if inventory.is_file():add('3.1 original simulation inventory','All 999 native TAR scene lists, train/validation durations and exact scene IDs','verified every published simulation shard map',inventory,'Full sample bytes are verified only for scenes and intervals actually downloaded.')
    large=M/'spatialnet_large_eight_updates/summary.json'
    if Path('results/logs/hour_scale_training_policy.json').is_file():
        add('3.5 compute and authors’ training duration','All seven publications checked for training or inference regime and reported wall time','audited from original sources and native logs','docs/training_time_audit_ko.md','The SpatialNet author LibriCSS stopping epoch and training duration remain unknown. Explicitly deferred source-training workflows retain their checkpoints.')
    time_study=M/'spatialnet_training_timing/summary.json'
    if time_study.is_file():
        add('3.5 SpatialNet measured training throughput','101 contiguous wall-clock intervals covering 2,020 updates in one local Small process','measured',time_study,'Includes waveform I/O, simulation, optimization and checkpointing. No original-author duration or Large convergence estimate.')
    word_study=Path('results/recovery_oracle/notsofar_fixed_word_identity/summary.json')
    if word_study.is_file():
        add('A, C, E speaker-supported word recovery','129 meetings, 25,186 reference turns and fixed predicted-speaker correspondence for four diarizers on the identical single-channel ASR','measured',word_study,'The baseline lexical scoring permutation uses the reference. Word coverage excludes insertions, which are logged individually. The assigned-only rule withholds unsupported speaker credit.')
    demo=M/'patse_author_activity/summary.json'
    if demo.is_file():add('3.5 PATSE author audio, A overlap','All 15 publisher outputs on the same English TEIDAN conversation with identical Silero VAD','measured output agreement',demo,'One original four-channel excerpt. No independent speaker-time labels or transcripts were furnished with these files.')
    part=M/'phasecoder_rsl_test/recovered_first60/completion.json'
    if part.exists():add('3.5 PhaseCoder official checkpoint','Original 95-leaf encoder on the first 60 verified native test WAVs in archive order','executed original weights',part,'Whole-archive checksum, exact paper VAD and physical bin conventions have separate verification.')
    full=M/'phasecoder_rsl_test/whole_test_directory.json'
    if full.is_file():
        add('3.5 PhaseCoder original test directory','All original test recordings, two gain profiles, original embeddings and all three direction/distance heads','whole archive checked',full,'The complete directory is verified against the publisher checksum. Local VAD and angular coordinate conventions remain qualified.')
    env=M/'phasecoder_rsl_test/original_conditions/summary.json'
    if env.is_file():
        add('B, E original RSL disturbances','Position-matched original recordings with phone babble, fixed cardboard obstruction, moving-angle laptop obstruction and undisturbed control','measured',env,'Noise source onsets, SNR, precise per-take laptop angles and a historical model evaluator remain unavailable.')
    full_init=Path('results/failure_analysis/notsofar_initializer_full/summary.json')
    subset=M/'phasecoder_rsl_test/channel_subsets/scores/summary.json'
    if subset.is_file():add('B, C, E physical microphone subsets','Every pair, triplet and full array on all original RSL test frames. Paired gain, damage, physical geometry and embedding consistency','measured',subset,'One-microphone native geometry yields nonfinite output on real speech. A single target occupies each recording. Oracle subset choices use the evaluation label.')
    cost=M/'notsofar_device_adaptation/measured_device_training_time.json'
    estimate=M/'notsofar_device_adaptation/first_pair_inference_cost.json'
    if estimate.is_file():add('3.6 inference workload projection','All 160 measured source durations and enrolled stream counts compared to first paired native stage timers','measured workload and conditional projection',estimate,'One shared meeting supplied timing samples. New speech recognition on every separated stream is an additional inference cost.')
    confidence=M/'phasecoder_rsl_test/confidence/summary.json'
    if confidence.is_file():add('E confidence calibration and damage','Angular posterior reliability, abstention coverage, and fixed acceptance rules on the original 80 RSL test recordings','measured',confidence,'Direction decisions on active single-target frames. Both input gains must already have been evaluated.')
    if cost.is_file():add('3.6 normal training-time check','Five authenticated epoch timers per device on the two development and two first test devices','measured',cost,'Input synthesis determines per-recording windows. Training loop times exclude frontends, ASR and capacity waits.')
    for update in (1000,2100):
        ck=M/'spatialnet_intermediate_dev'/str(update)/'summary.json'
        if ck.is_file():add('3.5 SpatialNet full development ASR',f'{update} intermediate optimizer updates across the complete LibriCSS session0','measured',ck,'CPU original BLSTM/Kaldi. A development session and partial local training do not validate author end-of-training performance.')
    support=Path('results/failure_analysis/notsofar_nsd_support/summary.json')
    if support.is_file():
        add('A, C enrollment and selection failure','Classification of every initial SC activity miss by identity availability, native 10 ms window support and positive posterior','measured',support,'Each original utterance has two device captures. A fixed initial mapping and coverage threshold define the scope.')
    cross=Path('results/recovery_oracle/notsofar_sc_array/summary.json')
    if cross.is_file():
        add('B, C, E physical array and model complementarity','All 80 official meeting pairs, fixed predicted identity, per-turn success matrix, uniquely recovered and damaged turns','measured',cross,'Upper bound for three single-channel DCF precursor actions with the two original arrays. No oracle at inference or lexical recovery claim.')
    if full_init.is_file():
        add('A, C, E NOTSOFAR native SC and NSD activity','Full challenge cohort paired NIST-checked DER changes and fixed-enrollment per-turn gains and losses','measured',full_init,'Uses the available DCF checkpoint and estimated spectral clustering enrollment on one channel of each array. The primary challenge cohort has 80 meetings and 160 physical devices.')
    notes=Path('results/reference_review/individual_design_review.csv')
    if notes.is_file():
        add('4.4 visual review','Individual visual design annotations for 60 sources and extractable font metadata from their matching PDFs','visually inspected',notes,'Rasterized and outlined labels do not expose font names. The archive also contains source papers and duplicate representations.')
    mcorec=M/'mcorec_development_diarization/summary.json'
    if mcorec.is_file():add('2, 4.1, A MCoRec labeled mono development','Complete four-model NIST-checked development diarization and mapped per-turn failures','measured development diagnostic',mcorec,'All 25 development sessions participated in checkpoint selection. The released 67-session test roster has no timed speech references.')
    rs=M/'phasecoder_rsl_test/recovered_first60/native_scores.json'
    if rs.is_file():add('4.1 PhaseCoder RSL2019','Both frozen gain profiles on the same 60 retrieved original test recordings','measured estimation and coverage',rs,'Separate denominators for abstentions and angle MAE. Absent author bin bounds prevent a definitive physical elevation evaluation.')
    paired=M/'mcorec_development_diarization/count_and_activity.json'
    if paired.is_file():add('A, 4.5 duration and counts','Paired mono development comparison of DER and first-stop count error on 25 original MCoRec recordings','measured original annotations',paired,'Development checkpoint selection and sparse no-overlap support limit generalization to a held-out test or a causal mechanism.')
    nf_inputs=M/'mca_joint_near_field/features.json'
    if nf_inputs.is_file():add('3.4 MCA NF-Sim training input','Six reconstructed native rooms with full waveform equality, aligned publisher word times and original Kaldi enrollment','verified training inputs',nf_inputs,'Only source-clock word interiors and time outside annotated source turns are labeled. Early images and synthetic room geometry refer to the rendering.')
    nf_score=M/'mca_joint_near_field/source_evaluation.json'
    if nf_score.is_file():add('3.5, B MCA near-field training comparison','Two original-width joint training models with identical initialization, update budget and held-out source targets','measured',nf_score,'Six substituted windows, 240 updates, oracle enrollment, six original validation scenes. Historical NF-Sim composition and the full 1,700-hour training model are unavailable.')
    decomp=Path('results/failure_analysis/beyond_der_ami_concurrency/summary.json')
    if decomp.is_file():add('A, 4.5 AMI reference concurrency','Native false-alarm speaker time and confusion by concurrent reference and predicted count for all 128 outputs','reconciled with NIST-checked scores',decomp,'Four meeting series and locally trained checkpoints. Exact first-stop counts measure cardinality only.')
    for phase in ['available_pair','all']:
        ami=M/'beyond_der_ami_eda'/phase/'summary.json'
        if ami.is_file():add('3.5, A Beyond DER '+phase,'Local EDA and TA on identical original AMI microphones with NIST parity and turn comparison','measured',ami,'The initial training corpus is local. A paired microphone is a repeated measure of the same meeting.')
    if large.is_file():
        add('3.4, 4.1 SpatialNet Large','Original full source pool and equal-update Small/Large comparison on 54 utterances','measured',large,'Eight updates and evaluation-only reference stream choice. Full training is outstanding.')
    for phase in ('dev','test'):
        folder=M/'mca_five_epoch_local_teacher'/phase
        f=folder/'summary.json' if (folder/'summary.json').exists() else folder/'first.json'
        if f.exists():add('3.4 MCA KD '+phase,'Five session-specific epochs and native post-adaptation scoring','executed on listed sessions',f,'Teacher, initial NSD, adaptation frontend and domain are qualified reconstructions.')
    if (M/'notsofar_challenge_devices/roster_complete.json').is_file():
        add('2.1 original evaluation set','CHiME-8 Task 2 eval-small 80 meetings, both assigned arrays and original turn labels','matched to the expanded local corpus',M/'notsofar_challenge_devices/roster_complete.json','Eligible input identity alone does not establish an original trained model.')
    if (M/'notsofar_challenge_devices/summary.json').is_file():
        add('A, B, C, E paired devices','All four local diarizers on both original evaluation arrays','measured',M/'notsofar_challenge_devices/summary.json','Physical devices and placement vary together. Misses and recoveries quantify matched activity.')
    if (M/'notsofar_device_identity/summary.json').is_file():
        add('A, C, E fixed identity','80 paired meetings with reference-free cross-device speaker matching, stratified by activity, overlap and reappearance','measured',M/'notsofar_device_identity/summary.json','Full-timeline linking can only recover IDs present in the first device roster.')
    for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
        f=M/'notsofar_channel_fusion'/cohort/'summary.json'
        if f.is_file():add('3.4, B, C, E '+cohort,'Fig. 1(d) NSD fusion and estimated-prior subset ablations on original arrays','measured',f,'All acoustic inputs and i-vectors are per channel. Initial speaker identities and ASR come from microphone zero.')
        f=M/'notsofar_device_adaptation'/cohort/'support.json'
        if f.is_file():add('3.4, A, E '+cohort,'Actual Eq.14 seven-channel adaptation on official recordings, window availability and post-generation GT audit','measured',f,'Exact segment grouping and author teacher are unpublished. A single estimated identity can generate only a single-identity class label.')
        f=f.parent/'KD.json'
        if f.is_file():add('3.4, 4.1 '+cohort,'Five-epoch local-teacher NSD adaptation and organizer word attribution on the actual target devices','executed on eligible devices',f,'Estimated spatial labels without author RTM. Raw Whisper words do not measure enhancement by a final MC separator.')
        h=Path('results/recovery_oracle/notsofar_native_actions')/cohort/'summary.json'
        if h.is_file():add('C, E '+cohort,'Per-turn native 15-action comparison, fixed speaker mapping, word alignment and separate timestamped insertions','measured on eligible paired devices',h,'Development selects one fixed action. The recorded action union uses reference labels. Repeated devices share one meeting.')
        sep=M/'notsofar_adapted_separation'/cohort/'summary.json'
        if sep.is_file():add('3.4, 4.1, C, E '+cohort,'Estimated adapted NSD, MC Conformer, cited MVDR and freshly decoded Large-v3 output on original microphone arrays','measured for registered local branch',sep,'The three-slot separator has six optimizer updates. Full model training and the paper benchmark remain outstanding.')
        transfer=M/'notsofar_joint_checkpoint'/cohort/'summary.json'
        if transfer.is_file():add('C, E repeated decoder '+cohort,'Paired full-reference-word gains, losses and union of two actually decoded multichannel checkpoints','measured',transfer,'The MC training scope and attention head counts differ. The recovery upper bound uses the reference.')
        risk=Path('results/failure_analysis/notsofar_separated_words')/cohort/'summary.json'
        if risk.is_file():add('E extra-word audit '+cohort,'Every fixed-identity insertion tagged against reference activity, cross-stream timing and two collars','measured on native recognized outputs',risk,'Simultaneous matching tokens on different streams and words outside annotated speech are diagnostic labels.')
        c=Path('results/failure_analysis/notsofar_word_consistency')/cohort/'summary.json'
        if c.is_file():add('E acoustic agreement '+cohort,'Acoustic agreement, relative level and fixed-identity word-insertion calibration','measured on eligible streams',c,'Only multi-output devices with retained waveforms and defined energy. The constant predictor and threshold are frozen on development.')
        p=M/'notsofar_native_whisper'/cohort/'summary.json'
        if p.is_file():
            add('4.1 organizer ASR '+cohort,'Native Whisper Large-v3 plus organizer tcpWER on original unseparated device audio','measured',p,'Device-wise raw and oracle controls. These words do not measure separation by the published MCA model.')
        for folder,label in [('notsofar_challenge_sc_nsd','SC and native estimated NSD'),('notsofar_challenge_nsd_spatial','Native NSD-initialized WPE/cACGMM')]:
            p=M/folder/cohort/'summary.json'
            if p.is_file():
                add('3.4, 4.1 MCA '+cohort,label+' on identical original NOTSOFAR microphone inputs','measured',p,'Independent RTM and original final multichannel checkpoint remain unavailable.')
    if (M/'mmau_speaker_count/summary.json').is_file():
        add('4.1 A audio reasoning and counting','All 29 MMAU speech Counting questions, full clips versus truncated inputs','measured',M/'mmau_speaker_count/summary.json','DIRECT receives answer choices. Frozen EEND uses audio only. Annotated identities and time-aligned speech are unavailable.')
    add('2.2–2.4','Read-only synchronized waveform access','implemented','evaluation/io.py','Only documented inter-channel synchronization supports combining mono files.')
    add('2.5, 4.3','Thresholds, leakage units, ID assignment, time collars','documented by experiment','docs/evaluation_protocol.md','Shared source dialogues are identified in transfer analyses. Exploratory test comparisons are labeled.')
    add('4.1','Within-task metrics and timing scopes','measured for eligible pairs','results/tables/measured_task_performance.csv','Unmeasured FLOPs/RTF/GPU cells remain blank. No global ranking.')
    add('4.1 data coverage','Seven models crossed with local datasets','mapped','results/tables/baseline_dataset_availability.csv','Availability is independent of task suitability and full paper reproduction.')
    add('4.2 A–E','All 35 experiment-by-model combinations with evidence, evaluation unit and open conditions','mapped','results/tables/baseline_experiment_coverage.csv','Audio reasoning, directions, speaker activity, waveforms and recognized words have different observable outcomes.')
    add('A.1–5','Speaker, utterance, overlap, confusion, ASR; duration, insertion and return','partial','results/observations/experiment_status.json','Available GT and native predicted modalities differ across datasets.')
    add('A, 4.3 per utterance','GT conditions and missing fields','indexed','results/failure_analysis/ground_truth_utterances.jsonl','Predictions and recovery actions join by recording and utterance in the corresponding experiment.')
    add('B IPD/ILD/SCM/DOA','Spatial features, channel subsets and reference choice','partial','results/observations/experiment_status.json','Fixed-input learned networks support only compatible subarrays or their registered interventions.')
    if (M/'spatialnet_representation_ablation/figure.json').exists():
        add('B learned representations','IPD/ILD/multiband residual removal at 1,000 updates','measured for registered split',M/'spatialnet_representation_ablation/summary.json','Nine probe validation scenes, four acoustic validation scenes. Fully trained feature-removal retraining outstanding.')
    if (M/'notsofar_matched_acoustics/summary.json').is_file():
        add('A, B acoustic conditions','Matched source SNR, speech interference, early/late energy and overlap','measured on 13 target images',M/'notsofar_matched_acoustics/summary.json','Three independent scenes. These energy ratios do not provide room RT60.')
    for block in ('ta','eda'):
        p=M/'ramc_reference_counts'/block/'summary.json'
        if p.exists():add('A participant counting '+block,'Identical native predictions under event-track and participant references on 43 verified RAMC conversations','measured',p,'Corpus-specific post-hoc annotation semantics; training weights are local.')
    for split in ('dev','test'):
        p=M/'mca_five_epoch_local_teacher'/split/'failure_all/condition_effects.json'
        if p.exists():add('A, E adaptation conditions '+split,'Complete paired recordings, NIST and leave-one-recording-out sensitivity with five-epoch training time','measured',p,'Local teacher. The development recordings share one parent session.')
    for n in (10,80):
        p=M/'notsofar_native_whisper/test'/f'timing_{n}_meetings/summary.json'
        if p.exists():add('4.1 original ASR efficiency '+str(n),'Paired-array native word-decoding time and peak CUDA allocation','measured',p,'Single original microphone per device; excludes model training and separated output decoding.')
    add('B direction information','Official PhaseCoder checkpoint on measured positions','partial','docs/phasecoder_locata.md','Unresolved conventions are explicit. Monophonic input cannot support multichannel localization.')
    add('C fixed vs oracle','Same initial misses; fixed and rematched identity','measured for registered population',M/'libricss_joint_failure/estimated_alignment_summary.json','Activity recovery is distinct from reference-correct words.')
    add('C separation transfer','Matched source recovery and 400-step blind separation','partial',M/'locata_arraydps/summary.json','Oracle source count and matched source assignment apply to this evaluation.')
    add('D policies','Fixed, full, random, quality, confidence and offline oracle','partial','results/observations/experiment_status.json','Device timing and decision inputs differ across protocols. Some budgets replay recorded action costs.')
    add('D live costs','Actual candidate detection and selected second pass','measured for registered population',M/'spatialnet_selective_asr/summary.json','Supplied utterance boundaries, 54 recordings with one utterance each.')
    for key,scope,folder,limit in [
        ('B, C speaker-specific subsets','4,479 turns with fixed speaker assignment','speaker_channel_choice','Channel preference measures reference activity. Past verified decisions are privileged.'),
        ('C matched extractors','Identical source images across 4- and 7-channel sampling, MCA and SpatialNet','notsofar_matched_extractors','Five validation crops. Source count or activity is supplied to the corresponding model.'),
        ('D, E shared recording costs','Channel choices per speaker or per turn under identical budgets','speaker_channel_budget','Hindsight action allocation. No deployable source identity or ASR is assumed.')]:
        if (M/folder/'summary.json').is_file():
            add(key,scope,'measured for registered population',M/folder/'summary.json',limit)
    add('E errors','False and damaged recovery and additions to target transcripts','partial',M/'replay_proposed_phrases/summary.json','Unmatched words alone cannot establish generative acoustic hallucination.')
    add('E confidence','Development-fitted confidence and test transfer','partial','docs/existence_calibration_followup.md','Count-existence confidence is task-specific. A calibrated detector of arbitrary false recovery is outstanding.')
    add('4.4 all supplied references','Visual review including nested files','audited','results/reference_review/figure_audit.json','Review evidence and design inventory are separate from research scores.')
    figures=json.loads(Path('results/figures/requested_figure_status.json').read_text())
    for i in range(1,13):
        r=figures[str(i)]
        add(f'4.4 Figure {i}',r['title'],r['status'],'results/figures/requested_figure_status.json',r.get('reason','See task-specific figure entries and captions.'))
    add('4.4 production','Vector PDF/SVG, PNG DPI, English caption, source CSV','format checked','results/logs/presentation_validation.json','Applies to enumerated figure hashes.')
    add('4.5 Evaluation Report','Native tasks and reproduction differences','published','results/observations/evaluation_report.pdf','Only executed experiments contribute quantitative results.')
    add('4.5 Observation Report','Questions, evidence, alternatives, implications and limitations','published','results/observations/research_observation_report.pdf','Hypotheses are distinct from measured effects.')
    add('5 code and environment','Seeds, upstream revisions, environment and own source snapshot','archived','results/logs/reproducibility.json','Each weight and command is scoped to its experiment receipt.')
    add('5 blockers','Original recipes and private, licensed or deferred prerequisites','explicit','docs/remaining_reproduction_requirements.md','Full original tables across the seven baselines remain incomplete.')
    missed=Path('results/failure_analysis/beyond_der_missed_speakers/summary.json')
    if missed.is_file():
        add('A speaker-level miss','Four local TA/EDA checkpoints; recall below 5%, exactly zero recall and solo frame outcomes',
            'measured',missed,'Five to eight active speakers for the paired comparison. The original Table V corpus and weights differ.')
    for profile in ('gated_duration','hybrid_duration'):
        loss=M/'beyond_der_local_loss_comparison'/profile/'scores/summary.json'
        if loss.is_file():
            add('3.5 Beyond DER loss comparison',profile+' local 150-epoch training, full LibriCSS and NOTSOFAR evaluation',
                'measured',loss,'The original 80 kh pretrained backbone and original full benchmark remain outstanding.')
        native=loss.parents[1]/'mcorec/summary.json'
        if native.is_file():
            add('4.1 Beyond DER MCoRec',profile+' full development DER and held-out participant count',
                'measured',native,'The 25 development recordings inform checkpoint selection. The 67 test rosters lack verified active-speaker time.')
    comparison=Path('results/tables/spatialnet_libricss_paper_table_vii.csv')
    if comparison.is_file():
        add('4.1 SpatialNet Table VII', 'Published raw, Small and Large WER in six conditions; local raw and 1,000-update Small WER over the same 4,479 test utterances',
            'raw-channel control and intermediate checkpoint measured',comparison,
            'The final trained Small and Large results remain open. The paper rounds WER to one decimal place.')
    add('Host incident','Root cause and surviving evidence','confirmed','results/logs/host_incident_20261122/boot_audit.json','Restored read-through source availability is independently verified when used.')
    with OUT.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(len(rows),'requirements linked to existing artifacts')


if __name__=='__main__':
    main()
