"""Measured results from the full-session geometry, matched-identity and AMI studies."""
import json
from pathlib import Path
from reportlab.platypus import PageBreak

M=Path('results/metrics')


def load(path):
    return json.loads(path.read_text())


def measured_recovery(r):
    missed=Path('results/failure_analysis/beyond_der_missed_speakers')
    if (missed/'summary.json').is_file():
        import csv
        with (missed/'paired_crowded.csv').open() as stream:
            rows=[v for v in csv.DictReader(stream) if v['profile']=='hybrid_alpha2']
        r.h('Beyond DER speaker misses on local recordings with five to eight active speakers',2)
        r.table(['Dataset / split','Speaker-recordings','TA misses','Hybrid misses','Regained','New misses'],
                [[v['dataset']+' / '+v['split'],v['speaker_recordings'],v['baseline_missed'],v['model_missed'],
                  v['no_longer_below_5pct'],v['newly_below_5pct']] for v in rows])
        r.p('A miss is less than 5% correctly attributed reference speaking time under the recording-level assignment. Regained speakers cross that threshold. The underlying speaker table also gives zero-recall counts and separates solo speech attributed to another identity, silence and overlap. The Table V corpus and pretraining used in the original publication differ from these local conditions.')
    for profile in ('gated_duration','hybrid_duration'):
        path=Path('results/metrics/beyond_der_local_loss_comparison')/profile/'scores/summary.json'
        if path.is_file():
            study=load(path)
            r.h('Local Beyond DER loss comparison, '+profile,2)
            r.table(['Dataset','Model','Recordings','Pooled DER','Exact count','Count bias'],
                    [[v['dataset'],v['profile'],v['meetings'],f"{v['DER']:.1%}",f"{v['exact_count']:.1%}",
                      f"{v['count_bias']:+.2f}"] for v in study['rows'] if v['cohort']=='5-8'])
            r.p(study['scope'])
        mcorec=path.parents[1]/'mcorec/summary.json'
        if mcorec.is_file():
            native=load(mcorec)
            d,t=native['development'],native['test']
            r.p(f"MCoRec {profile}. On {d['recordings']} checkpoint-selection recordings, NIST-checked pooled DER was {d['DER']:.1%} and equal-recording mean JER was {d['recording_mean_JER']:.1%}. On {t['recordings']} held-out recordings the model matched the target roster size {t['roster_matches']} times with a mean absolute count difference of {t['roster_MAE']:.2f}. No test speaker-time reference was available.")
    r.flow.append(PageBreak())
    r.h('Identity alignment changes the estimated value of recovery')
    r.p('The machine-readable table results/tables/measured_task_performance.csv gives each cohort, metric, counting unit, confidence interval when available, timing scope and source artifact with SHA256. Missing cost fields mean unmeasured in that cohort. Percentages stored as fractions in the table are displayed as percentages in this report.')
    upper=load(M/'libricss_joint_failure/summary.json')
    fixed=load(M/'libricss_joint_failure/estimated_alignment_summary.json')
    r.p(f"Research question. Do additional models cover utterances missed by the strongest fixed action? The cited LibriCSS initializer missed {fixed['missed']} of {fixed['n']:,} reference utterances in 54 held-out recordings. A miss requires less than 5% correctly assigned activity. A recovery requires at least 50% coverage. All five actions use the same marked utterances.")
    r.table(['Action','Recovered with independent TA reference matching','Recovered with estimated ID alignment','Previously covered falling below 50%'],[
        [title,upper['actions'][key],fixed['profiles'][key]['recovered'],fixed['profiles'][key]['initially_good_lost']]
        for key,title in [('SC_spatial','SC + spatial'),('NSD_spatial','NSD + spatial'),('TA_baseline','Decoupled TA'),('TA_alpha1','Hybrid TA, α=1'),('TA_alpha2','Hybrid TA, α=2')]])
    r.p(f"With independent session-wide reference matching for each TA output, the joint oracle covers {upper['union']} utterances and the strongest fixed action covers {upper['best_fixed_count']}. The difference is {upper['oracle_gap']} utterances, with a nine-parent bootstrap interval of {upper['oracle_minus_best_fraction_95ci'][0]*100:.2f} to {upper['oracle_minus_best_fraction_95ci'][1]*100:.2f} percentage points. With positive-overlap assignment between each TA output and the initial predicted streams, the joint oracle and the best single action each cover {fixed['union']}. This diagnostic uses whole recordings, including future audio. A speaker absent from the initial ID set would require a new identity.")
    r.p(f"Of {fixed['initially_good']:,} initially covered utterances, the SC spatial action reduces coverage below 50% for {fixed['profiles']['SC_spatial']['initially_good_lost']}. The raw-channel recognizer correctly transcribes all words in {upper['initial_misses_with_exact_raw_ASR']} initially missed utterances when supplied reference boundaries. The separately stored word errors do not measure lexical recovery following these five actions. Potential design implication. Evaluate speaker insertion and identity verification before attributing an oracle gain to dynamic model selection. The official split reuses source utterances across partitions in {upper['source_reuse_occurrences']} test occurrences.")
    r.fig('libricss_joint_activity_heatmap')
    r.p('Evidence files include results/recovery_oracle/libricss_estimated_alignment.csv, the alternative matched matrix in the same directory, and both summary files under results/metrics/libricss_joint_failure.')
    r.flow.append(PageBreak());r.h('Measured geometry and source recovery on complete LOCATA recordings')
    arr=load(M/'locata_arraydps/summary.json')['summary']
    ev=next(row for row in arr if row['split']=='eval')
    demo=load(M/'arraydps_author_examples/summary.json')
    r.p('Research question. Does blind separation improve the source signal on a new real microphone array? Every static multi-source benchmark2 recording was processed with four original microphones in their acquisition order. Each run used one 400-step sample from the official ArrayDPS model, the physical source count, and the complete recording. Measured coordinates enter this analysis after blind inference. Four-source scenes extend the original evaluated speaker counts.')
    r.p(f"Extended STOI used the independent pre-playback VCTK signals with source-to-array registration from paired VAD boundaries. Among {ev['targets']} sources in {ev['recordings']} evaluation recordings, mean eSTOI was {ev['raw']:.3f} on channel zero and {ev['separated']:.3f} on the separated image. The paired mean change was {ev['mean_gain']:+.3f}, with a recording-bootstrap 95% interval of [{ev['ci_low']:+.3f}, {ev['ci_high']:+.3f}]. One source improved. The two development recordings and five sources are stored separately. Shifting the reference by another −5 or +5 ms gave mean changes of {ev['minus5ms']:+.3f} and {ev['plus5ms']:+.3f}. Geometry, source count, room, microphone response and domain may all contribute. This experiment cannot isolate a causal angle effect.")
    r.fig('locata_spatial_recovery')
    r.p(f"The released SMS-WSJ author demonstration provides a complementary check. For {demo['examples']} selected scenes, the published mono mixture and the published maximum-likelihood output score {demo['raw_mean_db']:.2f} and {demo['author_ML_mean_db']:.2f} dB mean permutation-invariant SI-SDR against the reference-microphone images. The author's PyTorch implementation and an independent scorer agree. The public player contains only one mixture channel. These selected outputs cannot establish full test-set performance or constitute local three-channel inference.")
    paired=M/'locata_patse_paired_room/summary.json'
    if paired.exists():
        d=load(paired)
        r.flow.append(PageBreak());r.h('A paired comparison with the locally trained PATSE model')
        r.p('We constructed 3,000 one-minute training and 360 validation scene specifications with original LibriSpeech speech, official DNS point noise and gpuRIR. All 40 speaker IDs named in LibriReplay evaluation were excluded before splitting the source pool. The first room of each split was rendered, giving 28 training windows and 22 validation windows. The complete TIGER-Large-initialized PATSE network received 28 supervised Adam updates on Eqs. 12–14. This small training cohort, the choice of the reference microphone, the activity rule and the room generator limit the interpretation of the transfer. The unpublished original 56 hours have not been recovered.')
        r.p(f"The same {d['targets']} LOCATA evaluation sources now also have complete PATSE output with measured oracle direction. Mean eSTOI changed by {d['patse_gain']['mean']:+.4f} from the unprocessed mixture, with a recording-bootstrap 95% interval of [{d['patse_gain']['ci_low']:+.4f}, {d['patse_gain']['ci_high']:+.4f}]. PATSE alone improved {d['patse_only']} sources, ArrayDPS alone improved {d['array_only']}, both improved {d['both_improved']} and neither improved {d['neither']}. A per-source oracle allowed to retain the raw signal yields {d['upper_gain']['mean']:+.4f} mean eSTOI. Small positive changes may be sensitive to registration. These results measure acoustic quality and span a single room dataset. They do not establish a general advantage for a learned scheduler or the paper-trained PATSE extractor.")
        r.fig('locata_acoustic_complementarity')
        r.p('Supporting records include results/tables/locata_paired_extractors.csv, measured GPU time per target, output hashes, assigned speaker tracks, and the full registration offsets. The source coordinates are ground truth at inference for PATSE. ArrayDPS uses an oracle count and its unlabelled outputs are assigned for scoring.')
    q=M/'patse_original_asr/activity_and_WER.json'
    if q.exists():
        a=load(q);s=load(M/'patse_original_asr/summary.json')
        r.h('PATSE downstream recognition control on LibriReplay and TEIDAN',2)
        r.p(f"The public LibriReplay index lists 1,140 target rows across 456 replay recordings. The four angular configurations share each clean source. All {s['targets']} distinct clean playback sources from {s['sessions']} sessions were transcribed once with Silero VAD and the full Whisper Large-v3 model. Pooled WER is {100*a['WER']:.2f}% ({s['errors']:,}/{s['words']:,} words), session-bootstrap 95% interval [{100*a['WER_ci95'][0]:.2f}%, {100*a['WER_ci95'][1]:.2f}%]. Time-based Silero recall and precision against the released clean activity annotations are {100*a['SAD_recall']:.2f}% and {100*a['SAD_precision']:.2f}%. VAD and decoding settings are declared local choices. We retained timed transcripts for three released PATSE output streams from a TEIDAN excerpt. Their release has no paired reference transcript. These are downstream controls and do not supply extracted-mixture WER on the complete paper benchmarks.")
    q=M/'wolf_spatial/summary.json'
    if q.exists():
        w=load(q);r.flow.append(PageBreak());r.h('WOLF central microphone array')
        r.p(f"The original WOLF corpus paper identifies a synchronized eight-microphone central array. In all {w['sessions']} locally available games we verified eight numbered mono PCM members with matching 48 kHz headers and frame counts. The input adapter preserves every sample in the source files and adds an ordered eight-channel view. First and last analysis windows were compared sample by sample to each individual file. No metric microphone geometry is assumed.")
        r.p(f"At one second per minute, {w['windows']} array intervals support {w['pair_windows']:,} microphone-pair measurements of phase concentration, signed level difference and GCC-PHAT. The principal spatial covariance eigenvalue fraction is also retained. Systematic sampling covers all games, including inactive intervals. Missing speaker-time and position labels prevent scoring DER, DOA error or feature effectiveness on this corpus.")
        r.fig('wolf_measured_array_pairs')
    q=M/'locata_acoustic_asr/scored_sentences.json'
    if q.exists():
        z=load(q);v=load(M/'locata_acoustic_asr/verified_summary.json')
        r.h('Original VCTK transcript verification on LOCATA',2)
        r.p(f"The corpus specifies VCTK playback but supplies no paired word labels. The full Edinburgh ZIP yielded 44,583 CRC-verified original transcript files. Dry-speech ASR proposed candidates. We verified the recordings independently using a frozen full-waveform correlation and coverage rule. Only {v['verified']} complete sentences from {v['tracks_with_verified']} of {v['tracks']} tracks passed across {v['comparisons']} comparisons. Other transcripts remain unscored. Playback text hypotheses were never treated as references.")
        r.table(['Partition','Action','Sentences','Words','Word errors','Exactly correct'],[[x['split'],x['action'],x['n'],x['words'],x['errors'],x['exact']] for x in z['conditions']])
        r.p('Each action used the same registered reference sentence boundaries and the fixed Silero/Whisper Large-v3 configuration. The verified subset is too small and selectively retrieved to infer a corpus-wide recovery rate. Cases, original text and independently hashed matched speech files are retained in results/metrics/locata_acoustic_asr.')
    q=M/'beyond_der_ami/summary.json'
    if q.exists():
        a=load(q);r.flow.append(PageBreak());r.h('Frozen Beyond DER transfer on both AMI microphone inputs')
        r.p('The same three previously trained local EEND-TA checkpoints were evaluated on all 16 held-out AMI meetings with their original distant microphone and headset mix. Each model uses the whole meeting, frozen thresholds and averaged weights. AMI did not supply training or development inputs. The independent NIST scorer checked all 96 outputs with zero collar and overlap included. The four independent meeting series provide limited uncertainty resolution. Feature and model RTF use shared GPU conditions.')
        r.table(['Input','Objective','DER','JER','First-stop exact','Count MAE','RTF'],[[i['channel'],i['profile'],f"{100*i['DER']:.1f}%",f"{100*i['JER']:.1f}%",f"{i['count_exact']}/16",f"{i['count_MAE']:.2f}",f"{i['RTF']:.4f}"] for i in a['conditions']])
        r.fig('beyond_der_ami_microphones')
        r.p('False-alarm time and confusion are counted per reference speaker-second. DER can exceed 100% when several erroneous streams remain active. The results establish transfer behavior of these local objectives and training data. Original pretraining and the complete author benchmark remain outstanding. The separate EDA transfer uses a fourth locally trained model. Full meeting scores, count decisions, references, checksums and turn-level errors are retained in results/metrics/beyond_der_ami.')
    q=M/'respeaker_geometry/summary.json'
    if q.exists():
        v=load(q)
        r.flow.append(PageBreak());r.h('RSL2019 array geometry and original test-directory recordings')
        r.p(f"The corpus authors published an oriented photograph with labels for MIC1–4. The manufacturer supplies the corresponding EAGLE board. We extracted the four microphone component centres and checked the PCM order acoustically against all 24 permutations on 16 calibration and 20 separate check files. The documented order ranked first in both. Its held-out median absolute pair-delay error was {v['selected']['check']:.2f} samples at 48 kHz. The second-ranked assignment had {v['ranked_by_check'][1]['check']:.2f} samples error. This validates the order in the inspected recordings; the board provides nominal component positions, not a per-unit survey.")
        q=M/'phasecoder_rsl_test/whole_test_directory.json'
        if not q.exists():q=M/'phasecoder_rsl_test/recovered_first60/native_scores.json'
        if not q.exists():q=M/'phasecoder_rsl_test/first_two.json'
        if q.exists():
            x=load(q)
            r.p(f"The original public archive contains a directory explicitly named test_data. We used the documented factory six-channel layout, selecting raw microphone columns 1–4 and excluding the processed output and playback reference. The measured results below cover {x['recordings']} archive members. The original 95 checkpoint tensors and all three heads were used. These measurements use independent WebRTC activity and two fixed gain profiles. The exact PhaseCoder paper subset and bin decoding remain qualified.")
            r.table(['Gain','Active frames','Abstentions','Signed Acc@10','Conditional MAE','Distance MAE'],[[i['profile'],i['active_frames'],i['abstentions'],f"{100*i['signed_accuracy10']:.1f}%",f"{i['signed_conditional_MAE_deg']:.2f} degrees",f"{i['distance_MAE_m']:.2f} m"] for i in x['profiles']])
        colab=M/'phasecoder_rsl_test/colab_whole/summary.json'
        if not colab.is_file():colab=M/'phasecoder_rsl_test/colab_first60/summary.json'
        if colab.is_file():
            d=load(colab);r.h('Replaying the published Colab head decoder',2)
            r.p(f"All {d['recordings']} source recordings used the same saved head probabilities, frame clock and activity mask as the signed-grid evaluation. The released notebook maps 37 directions to an unsigned grid with the endpoint excluded and displays an elevation class index. Its distance display assigns the last class to 6 m. The README describes this class as no source.")
            r.table(['Input gain','Active frames','Colab Acc@10','Signed Acc@10','Colab conditional angle MAE','Colab distance MAE on physical classes'],[
                [v['profile'],v['active_frames'],f"{100*v['colab_acc10']:.2f}%",f"{100*v['signed_diagnostic_acc10']:.2f}%",f"{v['colab_azimuth_conditional_MAE_deg']:.2f}°",f"{v['colab_conditional_physical_distance_MAE_m']:.2f} m"] for v in d['conditions']])
            r.p('The angle conventions imply different reference orientations. The original benchmark label encoding and exact speech-frame mask remain unverified. Relative accuracy under these two displays does not identify the historical training convention.')
        r.p('The separately retained first four ordinary release recordings repeat one physical playback utterance. They cannot support an independent-speaker population estimate. Full class probabilities, spatial embeddings, VAD masks, source hashes, acquisition receipts and firmware documentation are retained.')
    arrays=M/'phasecoder_rsl_test/channel_subsets/scores/summary.json'
    confidence=M/'phasecoder_rsl_test/confidence/summary.json'
    if confidence.is_file():
        d=load(confidence);r.flow.append(PageBreak());r.h('Confidence and damage when changing a direction estimate')
        r.p('Confidence sums the predicted probabilities of physical classes within 10 circular degrees of the emitted direction. Calibration uses emitted directions and records no-source decisions separately. The selection rules below always have access to both the original and common-gain outputs.')
        r.table(['Input','Emitted','Abstained','Mean confidence','Emitted Acc@10','ECE','Brier'],[
            [v['mode'],v['emitted'],v['abstained'],*[f"{v[k]:.3f}" for k in ['mean_confidence','emitted_accuracy','ECE','Brier']]] for v in d['calibration']])
        r.fig(d['figure'])
        r.table(['Switch rule','Changed input','Newly correct','Newly incorrect','Net change (pp)'],[
            [v['policy'],v['switched'],v['gained'],v['lost'],f"{v['delta_pp']:+.2f}"] for v in d['policies']])
    resources=M/'phasecoder_rsl_test/channel_subsets/native_compute.json'
    interaction=M/'phasecoder_rsl_test/channel_subsets/gain_interaction/summary.json'
    if interaction.is_file():
        d=load(interaction);r.h('Microphone subsets at a common level across the entire physical board')
        r.p('After the original PCM ablation, the same five retained channel combinations were evaluated at the common peak of their four-channel source. Every sensor retains its original relative level and clock. Four-channel decisions at common gain were checked against the original control.')
        r.table(['Mic labels','Raw Acc@10','Common gain Acc@10','Raw abstentions','Scaled abstentions','Gained','Lost'],[
            [v['subset'],f"{100*v['raw']:.2f}%",f"{100*v['common_peak']:.2f}%",v['raw_abstained'],v['scaled_abstained'],v['gained'],v['lost']] for v in d['rows']])
        r.fig(d['figure'])
    if resources.is_file():
        d=load(resources);r.h('Cost of the original PhaseCoder input and prediction heads')
        r.p('The same 250 ms original input frames and the actual board coordinates are used at every microphone count. XLA estimates FLOPs after compilation. Seven warm synchronized runs measure elapsed CPU time on the shared host. Storage, voice detection and resampling fall outside these timings.')
        r.table(['Mic IDs','Batch','GFLOPs/frame','Median ms/frame','Temporary MiB/batch'],[
            [v['subset'],v['batch'],f"{v['XLA_flops']/v['batch']/1e9:.3f}",f"{v['median_ms_per_frame']:.2f}",f"{v['temporary_bytes']/2**20:.2f}"] for v in d['rows']])
    if arrays.is_file():
        d=load(arrays);r.flow.append(PageBreak());r.h('Physical microphone subsets with the released PhaseCoder encoder')
        r.p(f"Evaluate all six pairs, four triplets and the complete four-microphone array in the same {d['recordings']} original recordings. Every subset uses raw PCM and the same {d['frames']:,} active frames. The released microphone-position function recomputes angles about the selected array centroid. Its output for each singleton was nonfinite on real speech.")
        r.table(['Mic labels','Acc@10','Gained vs. four','Lost vs. four','Abstentions','Embedding cosine to full'],[
            [v['subset'],f"{100*v['acc10']:.2f}%",v['gained'],v['lost'],v['abstained'],f"{v['mean_embedding_cosine']:.3f}"] for v in d['subsets']])
        r.fig(d['figure'])
        r.p(f"Four microphones supplied {d['full_correct']:,} correct frames, and the best fixed subset supplied {d['best_fixed_correct']:,}. The per-recording and per-frame label-selected oracles supplied {d['recording_oracle']:,} and {d['frame_oracle']:,}. Neither selection rule is an available inference policy. Sensor selection changes both the waveform input and its geometry encoding.")
    conditions=M/'phasecoder_rsl_test/original_conditions/summary.json'
    if conditions.is_file():
        d=load(conditions);r.flow.append(PageBreak());r.h('Recorded interference and physical occlusion at matched target positions')
        r.p(f"The archive author’s test README identifies undisturbed laboratory playback, a phone playing babble at 90 degrees 0.75 m from the array, a cardboard obstruction at 0 degrees and 0.5 m, and a laptop 0.5 m away that changes angle with the target. The complete test directory contains {d['recordings']} recordings. All comparisons retain both input gains, native microphone order, the same VAD and the same signed class decoder.")
        r.table(['Input gain','Disturbance','Recordings','Active frames','Acc@10','Abstentions','Conditional MAE'],[
            [v['gain'],v['condition'],v['recordings'],v['active_frames'],f"{100*v['acc10']:.2f}%",v['abstentions'],f"{v['conditional_MAE_deg']:.2f}°"] for v in d['totals']])
        r.fig(d['figure'])
        for v in d['noise_direction']:
            r.p(f"With {v['gain']} input, {v['positions']} matched positions had disjoint target and phone tolerance regions. The model predicted a direction within 10 degrees of the phone on {100*v['clean_rate']:.2f}% of active frames with undisturbed speech and {100*v['babble_rate']:.2f}% with phone babble, averaged equally over target positions. The paired change was {v['delta_pp']:+.2f} percentage points (95% position interval {v['CI95_pp'][0]:+.2f} to {v['CI95_pp'][1]:+.2f}).")
        r.p('The phone activity clock, physical SNR, exact laptop angle and the original training label convention are unavailable. Directional coincidence alone does not identify which signal produced a prediction.')
    archive=M/'wolf_archive_annotations/summary.json'
    if archive.is_file():
        d=load(archive)
        r.p(f"The WOLF authors describe a manually segmented reference minute. A gzip CRC-checked scan of all {d['archives']} local game archives ({d['compressed_bytes']/1e9:.2f} GB, {d['regular_members']} regular files) found {len(d['non_media_candidates'])} members outside the documented media and playback descriptor formats. The authors' current Zenodo deposit restricts its files. The one-minute reference could not be scored on the local release.")
    q=M/'replay_utterance_references/summary.json'
    if q.exists():
        x=load(q)
        r.h('Recovering original utterance references in LibriReplay',2)
        r.p(f"All {x['original_archive']['utterances']:,} original LibriSpeech test-clean transcripts and FLACs were read from the MD5-verified OpenSLR archive. Of {x['streams']} distinct LibriReplay target streams, {x['unique_text_partition']} had a unique exact full-text partition into original same-speaker sentences. Independent audio registration, retained energy and order tests verified {x['verified_instances']} individual utterance instances spanning {x['verified_distinct_sources']} distinct original utterances. This conservative subset omits truncated, ambiguous or overlapping boundaries; sources in repeated physical configurations are counted once here. Input clocks and boundaries are qualified for later lexical recovery scoring.")
    for domain,name in [('beyond_der_voxconverse','VoxConverse v0.3'),('beyond_der_ramc','MagicData-RAMC')]:
        q=M/domain/'summary.json'
        if not q.exists():continue
        x=load(q)
        r.flow.append(PageBreak());r.h('Speaker counting on '+name)
        r.p(f"All {x['sessions']} official test recordings were evaluated with three frozen locally trained EEND-TA objectives. DER numerators were independently checked against NIST md-eval for all {x['conditions_scored']} recording/model conditions. The maximum absolute difference was {x['max_nist_difference_seconds']:.5f} seconds. Exact count uses the first stopping attractor, and DER pools reference speaker time. No training or model selection used this corpus.")
        selected=[i for i in x['conditions'] if i['group'] in ('1–8','5–8')]
        r.table(['Speakers','Objective','n','DER','JER','Exact count','Count bias'],[[i['group'],i['profile'],i['recordings'],f"{100*i['DER']:.1f}%",f"{100*i['JER']:.1f}%",f"{100*i['exact']:.1f}%",f"{i['bias']:+.2f}"] for i in selected])
        if domain=='beyond_der_voxconverse':r.fig('voxconverse_count_by_roster')
        r.p('Intervals, per-recording speaker counts, miss/false-alarm/confusion durations and speaker activity classifications are retained separately. These source-domain test runs use local training, which limits comparisons with the published pretrained model.')
    q=M/'patse_replay_transfer/summary.json'
    if q.exists():
        d=load(q)
        r.flow.append(PageBreak());r.h('PATSE pilot on speaker-disjoint physical LibriReplay mixtures')
        r.p(f"Three separate recorded dialogues supplied empirical inter-microphone delays at each location and target slot. All nine calibration speakers were excluded from this measured test subset. For {d['target_rows']} target streams in {d['recordings']} complete recordings ({d['sessions']} dialogues), the 28-update pilot reached {100*d['attributed_WER']:.2f}% attributed WER and {100*d['cpWER']:.2f}% cpWER. Single-channel single-output cpWER was {100*d['raw_single_output_cpWER']:.2f}%. Its reduced output capacity is included in the score. The four physical placements reuse the same source words.")
        r.fig('replay_patse_target_WER')
        angles=M/'patse_replay_transfer/target_angle_summary.json'
        if angles.is_file():
            v=load(angles)
            r.p(f"The configuration label gives the separation between slots 0 and 1. A target-specific lookup using every actual roster member yields a different nearest-neighbour angle for {v['different_from_slots_0_1']} of {v['target_streams']} streams. The corrected comparison conditions on the nearest roster member. Simultaneous activity changes within a dialogue.")
            r.fig('replay_patse_nearest_angle')
        r.p('The paper estimates target phase from physical coordinates. This original-domain test uses measured delay conditioning and independent pilot training. The protocol, waveform hashes, timed hypotheses and dialogue-bootstrap intervals are preserved.')
    q=M/'replay_verified_words/summary.json'
    if q.exists():
        d=load(q);r.h('Lexical recovery and damage under fixed reference boundaries',2)
        selected=[i for i in d['conditions'] if i['clock_s']==d['primary_clock_s']]
        r.table(['Overlap','Eligible','Clear boundaries','Recovered','Damaged','Raw WER','Target WER'],[[i['scope'],i['all_instances'],i['unambiguous_instances'],i['recoveries'],i['damaged'],f"{100*i['raw_WER']:.1f}%",f"{100*i['target_WER']:.1f}%"] for i in selected])
        r.p('Source boundaries were verified against original LibriSpeech waveforms. The same whole-recording VAD/Whisper transcripts were scored for raw and extracted outputs. A raw stream in overlap may contribute text to two target rows. Ambiguous VAD boundaries are retained with an exclusion flag. Results include two clock-sensitivity settings and a separate solo-speech estimate.')
    roster=M/'mcorec_roster/summary.json'
    if roster.is_file():
        d=load(roster);r.flow.append(PageBreak());r.h('Audio-only counting against the MCoRec participant roster')
        r.p(f"Publisher-listed participant IDs and labelled speaking IDs matched in {d['full_labelled_identity_agreements']}/{d['labelled_sessions']} training and development sessions, including {d['UEM_labelled_identity_agreements']} after clipping to the evaluation region. All four frozen models used only native mono speech. On the {d['test_sessions']} held-out recordings, the comparison target is the publisher roster. Test speech-activity references are unavailable.")
        r.table(['Architecture / objective','Exact roster matches / 67','Mean absolute difference','Signed difference'],[[a['profile'],a['exact_matches'],f"{a['mean_absolute_difference']:.2f}",f"{a['bias']:+.2f}"] for a in d['conditions']])
        r.fig('mcorec_target_roster')
    phr=M/'replay_phrase_attribution/summary.json'
    if phr.is_file():
        d=load(phr);r.flow.append(PageBreak());r.h('Tracking identifiable phrases across extracted speakers')
        r.p(f"The {d['primary_phrase_instances']:,} four-word phrase placements come from source-verified utterances in {d['primary_dialogues']} dialogues. Each phrase occurs once across all original reference texts for that dialogue. For each target stream we searched within ASR segments overlapping the translated source interval by at least 150 ms. The same rules were evaluated at three and five words.")
        r.table(['Raw phrase','Intended only','Intended + other','Other only','Absent'],[[label]+[next(i['count'] for i in d['conditions'] if i['n']==4 and i['raw_present']==present and i['category']==c) for c in ['intended_only','intended_and_other','other_only','absent']] for present,label in [(True,'Recognized'),(False,'Missing')]])
        r.fig('replay_wrong_stream_phrases')
        r.p('The frequent appearance of the same unique phrase on multiple outputs motivates checking cross-stream agreement when scoring recovery. In this experiment duplication may arise from cross-talk, limited target conditioning, or recognizer behavior. These are overlapping phrase instances on the same speech. The data do not distinguish which acoustic mechanism produced each transcript.')
    proposals=M/'replay_proposed_phrases/summary.json'
    if proposals.is_file():
        d=load(proposals);r.flow.append(PageBreak());r.h('What was added to each target transcript?')
        r.p(f"We enumerated all {d['candidates']:,} four-word candidates inside decoded target segments. The source reference is consulted only after matching other predicted streams and the raw transcript. The target references cover all 65 dialogues. A match can occur at any time in the matching source text.")
        r.table(['Candidate absent from raw','Count','Only intended source','Only another source','Unmatched'],[
            [label]+[next(v['total'] if key=='total' else v['count'] for v in d['conditions'] if not v['in_raw'] and v['duplicate']==dup and v['category']==cat)
            for key,cat in [('total','intended_only'),('count','intended_only'),('count','another_source_only'),('count','unmatched')]]
            for label,dup in [('One output',False),('Several outputs',True)]])
        r.fig('replay_candidate_source_support')
        r.p('Agreement between predicted streams alone was insufficient to verify target attribution. A four-word sequence absent from a source transcript can reflect a single ASR substitution or differences in tokenization. The number of unmatched word sequences does not estimate fabricated acoustic events.')
    live=M/'spatialnet_selective_asr/summary.json'
    if live.is_file():
        d=load(live);v=d['measured'];r.flow.append(PageBreak());r.h('Timed two-pass ASR with confidence-based reprocessing')
        r.p(f"Original session-0 Kaldi lattices set a lower-quartile margin threshold on 544 development utterances. Each of the 54 held-out recordings contributed one new source utterance. The cohort excludes all development source IDs, all IDs from the earlier first-utterance experiment and repeats within the new cohort. Original utterance boundaries were supplied.")
        r.table(['Inputs','Reprocessed','Changed transcript','Fully recovered','Newly damaged'],[[d['recordings'],d['triggered'],d['changed_words'],d['correct_recovery'],d['damaged']]])
        r.table(['System','Word errors','Words','WER'],[[name,d[k],d['words'],f"{100*d[k]/d['words']:.2f}%"] for name,k in [('Raw reference mic','raw_errors'),('Live confidence selection','errors'),('Reference upper bound on attempted outputs','attempted_oracle_errors')]])
        r.p(f"The raw cohort phase including confidence took {v['raw_wall_s']:.1f} s. Reading the synchronized arrays, running the 100-update Small separator, both-stream ASR, confidence comparison and output persistence brought the real CPU cohort wall time to {v['whole_wall_s']:.1f} s, for {v['source_seconds']:.1f} s of input and RTF {v['cohort_RTF']:.3f}. Scoring references were applied after output persistence. Concurrent machine load limits absolute time comparisons. The development threshold controls candidate admission and gives no hard compute limit.")
        if (M/'spatialnet_selective_asr/damage_mechanism.json').exists():r.fig('spatialnet_live_confidence_damage')
        r.p('The separate four-bin reliability table uses development exact-sentence labels and was also applied to selected test streams. It estimates sentence correctness. Follow-up evaluation with estimated boundaries and an independently trained separator is necessary for deployment conclusions.')
    partial_ramc=M/'beyond_der_ramc_repack/summary.json'
    if partial_ramc.is_file() and not (M/'beyond_der_ramc/summary.json').is_file():
        x=load(partial_ramc);t=[v for v in x['conditions'] if v['group']=='all']
        verified=(M/'ramc_official_member_identity/complete.json').is_file()
        r.h('MagicData-RAMC test conversations',2)
        provenance=('All 43 waveforms and all 43 transcripts matched the complete OpenSLR distribution by SHA256.' if verified else
                    f"{len(x['independently_matched_publisher_audio'])} waveform hashes matched publisher archive members at scoring time.")
        r.p("Three locally trained models processed the entire official test roster. "+provenance+" On the literal author RTTM conversion, pooled DER was "+', '.join(f"{v['profile']} {100*v['DER']:.1f}%" for v in t)+'. This conversion includes the G00000000 track for unattributed events.')
    for block in ['ta','eda']:
        counts=M/'ramc_reference_counts'/block/'summary.json'
        if counts.is_file():
            x=load(counts);r.h('MagicData-RAMC participant and event-track scoring',2)
            r.p(f"The {x['conversations']} original test dialogues contain two identified participants each. G00000000 labels {x['unattributed_events']:,} intervals with sound-event tags. The author preparer writes these rows to RTTM. The participant-only diagnostic removes the unattributed rows from the reference and scores the entire recording with identical model outputs.")
            r.table(['Local model','Reference','Count MAE','Exact / 43','Pooled DER'],[[g['profile'],g['reference'],f"{g['count_MAE']:.2f}",str(g['exact_count']),f"{100*g['pooled_DER']:.2f}%"] for g in x['conditions']])
            r.fig(x['figure'])
    dihard=M/'beyond_der_dihard_sample/summary.json'
    if dihard.is_file():
        d=load(dihard);r.h('DIHARD III publisher evaluation sample',2)
        r.p(f"The publisher provides a matched {d['seconds']:.2f}-second mono FLAC, RTTM and speech labels for {d['session']}. The union of the original {d['reference_turns']} speaker turns agrees with its speech labels. The four full-waveform scores used local EEND weights and matched NIST error times. The challenge UEM is unavailable for this sample.")
        r.table(['Local model','First-stop count','Reference speakers','Sample DER'],[[i['profile'],i['count'],i['reference_count'],f"{100*i['DER']:.2f}%"] for i in d['profiles']])
        r.p('The DIHARD III development catalog links to a DIHARD II example. The public NIST SRE 2000 sample has a Switchboard-2 header. Neither sample entered the corresponding target test score.')
    budget=M/'replay_processing_budget/summary.json'
    if budget.is_file():
        d=load(budget);r.flow.append(PageBreak());r.h('Selective target processing on original LibriReplay recordings')
        r.p(f"All {d['recordings']} physical arrays from {d['dialogues']} dialogues received the same raw Silero/Whisper first pass. Processing every supplied target with the 28-update PATSE model reduced cpWER edits on {d['improved']} recordings, increased them on {d['harmed']} and tied on {d['tied']}. Harmed recordings accumulated {d['harm_edits']} extra edits. The original release supplies the target directions and roster.")
        r.fig('replay_budget_word_errors')
        r.p(f"The ledger contains {d['raw_stage_seconds']:.1f} raw VAD/ASR stage-seconds, {d['full_extra_stage_seconds']:.1f} additional extraction and target decoding seconds, and {d['quality_seconds']:.2f} seconds for all channel-quality measurements. Each action is rounded up to 0.1 seconds for the exact binary knapsack. Confidence uses word density as a proxy. The oracle uses evaluation references. Conditional intervals resample dialogues while retaining the realized schedule. Schedules use measured time for budget admission. They do not measure a deployed scheduler, direction acquisition, or model startup.")
    for key,title in [('aishell4','AISHELL-4'),('alimeeting','AliMeeting')]:
        source=M/('beyond_der_'+key)/'summary.json'
        if source.is_file():
            d=load(source);pooled=[v for v in d['conditions'] if v['group']=='all']
            r.flow.append(PageBreak());r.h(title+' original Mandarin far-field test meetings')
            r.p(f"Three local EEND-TA checkpoints processed all {d['sessions']} original held-out meetings. The evaluation retains overlap, scores the full recording with zero collar and uses the recorded eight-channel mean for the mono frontend. NIST md-eval independently verified all {d['conditions_scored']} meeting/profile conditions with a maximum component difference of {d['max_nist_difference_seconds']:.6f} seconds.")
            r.table(['Objective','Exact count / 20','Pooled DER','Miss / FA / CF (%)','JER','Turns missed / total'],[[v['profile'],str(v['count_exact']),f"{100*v['DER']:.1f}%",' / '.join(f"{100*v[k]:.1f}" for k in ['MI','FA','CF']),f"{100*v['JER']:.1f}%",f"{v['turn_misses']} / {v['turns']}"] for v in pooled])
            r.p('The publisher supplied the meeting annotations and native evaluation audio. These transfers use locally trained weights. Repeated speakers and recording rooms may reduce the number of independent comparisons. The archived per-turn predictions retain source speaker identities, overlap and timing.')
    q=M/'beyond_der_local/analysis_eda/summary.json'
    if q.exists():
        x=load(q)
        r.flow.append(PageBreak());r.h('Matched EEND-EDA and EEND-TA architecture comparison')
        r.p('Both decoupled objectives used the same 128 original local training recordings, 61 development recordings, seed and 150-epoch schedule. Each model averaged its ten best validation checkpoints. The test inputs have identical full recording and source identities. EDA inference fixes the frame permutation independently for each recording. Original large-scale pretraining is missing.')
        nist=M/'beyond_der_local/nist_all_local/summary.json'
        if nist.is_file():
            v=load(nist);r.p(f"Independent NIST scoring verified {v['conditions']} local TA and EDA recording/profile conditions. The maximum absolute time-component difference was {v['max_abs_difference_seconds']:.6f} seconds.")
        r.table(['Corpus','Architecture','Sessions','DER','JER','Exact first stop','Turn misses'],[[i['dataset'],'EDA' if i['profile']=='eda_baseline' else 'TA',i['recordings'],f"{100*i['DER']:.1f}%",f"{100*i['JER']:.1f}%",i['exact_first_stop'],i['turn_misses']] for i in x['performance']])
        r.fig('beyond_der_attractor_count')
        r.p('Per-utterance coverage is stored for both architectures, including losses of previously detected speech. Identity assignments for this retrospective comparison are independently matched to the session reference. Each reported difference has a parent-session bootstrap interval.')

    q=M/'mca_original_simulation/beamforming/summary.json'
    if q.exists():
        d=load(q);v=load(M/'mca_original_simulation/summary.json')['stages']
        r.flow.append(PageBreak());r.h('Original NOTSOFAR simulation with source-aligned supervision')
        r.p('We acquired 12 predetermined three-second crops from six independent original 1000-hour release shards, using the authors’ train/validation partition. All seven PCM channels and three ground-truth slots retain their sample positions and scales. On all 12 crops, the sum of direct/early, late-reverberation and noise components agrees with the mixture within the quantization bound. The complete source archive spans 5.27 TB. Local receipts identify the byte range of every sample array from the pinned upstream revision.')
        r.p(f"The 61.1M-parameter Conformer separation component received six updates on three training scenes, using reference activity to condition the model. On six prespecified crops in three other scenes, mean absolute mask error fell from {v['val_initial']['frame_weighted_mask_mae']:.4f} to {v['val_after_train']['frame_weighted_mask_mae']:.4f} over {v['val_after_train']['frames']} unambiguous frame centres. Fourteen slots contained labelled speech. After the cited seven-microphone MVDR, mean target SI-SDR was {d['beamformed_mean_dB']:.2f} dB compared with {d['raw_mean_dB']:.2f} dB on the raw reference microphone. Only {d['improved']}/{d['active_scored']} improved. Each target used its original direct/early image with fixed slot identity. The noise head has no supervised term under the printed formula. A six-update oracle-activity pilot does not establish full MCA performance or causality.")
        r.p('The clip-level loss, native waveform hashes, activity flags, per-slot output RMS and timing are retained under results/metrics/mca_original_simulation. Source registration and the original room responses are known for this simulation. RTM, joint NSD/MC training and adaptation/distillation remain open.')
    q=M/'mca_original_simulation/spatial_oracle/summary.json'
    if q.exists():
        v=load(q);r.flow.append(PageBreak());r.h('Mask quality and the value of additional microphones')
        r.p('Research question. Does a wider microphone subset improve separation when uncertainty about target activity is held constant? Each comparison uses the same physical mixture, frame clock, reference microphone, ground-truth direct/early target image and exact set of 14 active target slots. We compute each method’s masks once on seven channels, then vary only the signal inputs to the beamformer. Oracle masks use the three released early images plus the residual signal.')
        r.table(['Mask source','2 microphones','4 microphones','7 microphones','Best fixed → per-slot oracle'],[
            [mask,*[f"{next(s['mean_gain_dB'] for s in v['results'] if s['mask']==mask and s['action']==action):+.2f} dB" for action in ['adjacent_pair','four_even','full']],
             f"{g['best_fixed_mean_dB']:+.2f} → {g['per_slot_oracle_gain_dB']:+.2f} dB"] for g in v['complementarity'] for mask in [g['mask']]])
        r.fig('mca_original_sim_spatial_masks')
        r.p('Interpretation. The seven-microphone configuration reproduced the cited implementation exactly. Increasing the aperture added more benefit with reference-derived masks. Under the six-update pilot the best fixed subset already recovered most of the attainable mean gain. This result supports testing mask or target verification before attributing poor performance to sensor count. Three simulated scenes, reference activity as model input, fixed subset geometry and undertraining limit the inference. This experiment measures acoustic target recovery and includes no ASR success criterion.')
    context=M/'mca_long_context/summary.json'
    if context.exists():
        c=load(context)
        r.flow.append(PageBreak());r.h('Temporal context in mask estimation and spatial covariance')
        r.p(f"The same {c['targets']} active targets in {c['crops']} crops from {c['scenes']} previously unused validation scenes were scored at the same microphone and on identical samples. The 3-second and 12.8-second transforms agreed exactly on their shared frame grid. All five actions used the original seven-channel recording, the six-update model where applicable, and known speaker activity.")
        r.table(['Changed operation','Paired SI-SDR change (dB)','Scene-bootstrap 95% interval','Targets improved'],[
            [i['change'],f"{i['delta_dB']:+.2f}",f"{i['low']:+.2f} to {i['high']:+.2f}",f"{i['positive']} / {i['targets']}"] for i in c['comparisons']])
        r.fig('mca_mask_and_covariance_context')
        r.p('Extending the learned mask context improved the mean on these targets. Extending the covariance window with the reference mask reduced mean SI-SDR. The speech mixtures and reference images vary over time. Six scenes and a model trained on three-second crops limit extrapolation to the original MCA system.')
    q=M/'patse_replay_geometric/first_dialogue/acoustic_summary.json'
    if q.exists():
        d=load(q)
        r.h('Geometric conditioning on one independent physical replay dialogue',2)
        r.p('The physical microphone centres come from the manufacturer PCB. The array pose and channel correspondence were estimated on three separate calibration dialogues. Median leave-one-dialogue-out pair-delay errors were 0.140, 0.221 and 0.369 samples at 16 kHz. Near-square symmetry leaves several internal label/rotation combinations close in predicted delay.')
        r.table(['Action','Target / placement pairs','eSTOI at −5 ms','Registered eSTOI','eSTOI at +5 ms'],[[key,i['targets'],f"{i['mean_eSTOI']['-80']:.3f}",f"{i['mean_eSTOI']['0']:.3f}",f"{i['mean_eSTOI']['80']:.3f}"] for key,i in d['actions'].items()])
        r.p('The four physical placements reuse all three source streams from one held-out conversation. The full-session cross-correlation with clean playback sets one timing shift for all actions. These twelve observations cannot support a population interval.')
        lexical=M/'patse_replay_geometric/first_dialogue/lexical_summary.json'
        if lexical.exists():
            details=load(lexical)['actions']
            r.table(['Action','Reference words','cpWER'],[[k,i['words'],f"{100*i['cpWER']:.2f}%"] for k,i in details.items()])
    integrity=Path('results/logs/spatialnet_complete_source_integrity.json')
    if integrity.exists():
        x=load(integrity);r.h('SpatialNet original training speech integrity',2)
        r.p(f"Both original OpenSLR archives passed the publisher MD5 checks. A second local read checked the SHA256 of each of the {x['files']:,} FLAC files. The one-, two- and three-source examples generated by the original mixer agree sample for sample across storage paths. The eighth and first periodic Small checkpoints were evaluated separately on the verified original mixer. Native gpuRIR allocation pressure interrupted subsequent batches. Each saved update can be resumed. Final model selection still requires the full training and development run.")
    probe=M/'spatialnet_original_sim_transfer/summary.json'
    paired=M/'spatialnet_eight_updates_libricss/summary.json'
    if probe.is_file() and paired.is_file():
        x=load(probe);y=load(paired)
        r.flow.append(PageBreak());r.h('SpatialNet after the first supervised updates')
        r.p(f"Training and validation used disjoint original NOTSOFAR simulation scenes for a linear active-speaker-count readout. On {x['validation_probe_frames']:,} eligible validation frames, the reference log spectrum gave {x['probes']['reference_log_spectrum']['correct']} exact counts, the initial representation {x['probes']['initial']['correct']} and the one-update representation {x['probes']['first_update']['correct']}. The three-scene fit and different feature dimensions limit comparisons.")
        r.fig('spatialnet_simulation_representation')
        s=x['gain'][0]
        r.p(f"Of {x['original_active_targets']} original source slots, {x['capacity_unassigned']} had no assignable stream under the two-output constraint. On the {s['targets']} targets from crops within capacity, the one-update blind separator changed SI-SDR by {s['mean_spatialnet_gain_dB']:.2f} dB. The six-update MCA path with reference activity changed it by {s['mean_MCA_gain_dB']:.2f} dB. Neither comparison estimates final model quality.")
        r.p(f"The eighth-update checkpoint processed the first published oracle-boundary utterance of each of {y['recordings']} held-out LibriCSS recordings ({y['parent_sessions']} parent sessions, {y['reference_words']:,} words). The same original BLSTM/Kaldi recognizer made {y['raw_word_errors']} errors on the raw channel and {y['separated_word_errors']} on the reference-selected best separated stream. WER increased from {100*y['raw_WER']:.2f}% to {100*y['separated_oracle_stream_WER']:.2f}%. The paired parent-session bootstrap interval for the increase spans {100*y['delta_WER_parent_CI95'][0]:.2f} to {100*y['delta_WER_parent_CI95'][1]:.2f} percentage points. Eight updates and one utterance per recording limit interpretation.")
    periodic=M/'spatialnet_first_periodic_libricss/summary.json'
    if periodic.is_file():
        v=load(periodic)
        r.p(f"The first regular checkpoint at update {v['optimizer_updates']} had {v['separated_word_errors']} separated-stream errors on the same {v['reference_words']} reference words, or {100*v['separated_oracle_stream_WER']:.2f}% WER. Raw WER remained {100*v['raw_WER']:.2f}%. The same native decoder, development setting, speech and stream selection were used. This exploratory comparison was scheduled after the eight-update evaluation and did not select a training epoch.")
    q=M/'beyond_der_simulation_audit/frozen_evaluation/summary.json'
    if q.exists():
        x=load(q);p=load(M/'beyond_der_simulation_audit/complete.json')
        r.flow.append(PageBreak());r.h('Original EEND mixture generation at one to eight speakers')
        r.p(f"The cited EEND generator and renderer produced {p['scenes']} original-derived recordings with {p['source_turns']} source placements and {p['hours']:.3f} hours of audio. Actual LibriSpeech clean 460-hour sources, the released MUSAN background recordings, original 16 kHz SLR26 impulse responses, the published speaker-dependent exponential pauses and the cited global-silence reduction were used. All source placements agreed sample for sample with the independent native renderer. Original training mixture identities, the full LibriSpeech 960-hour source pool and pretrained weights remain outstanding.")
        r.table(['Objective','Exact count / 8','Mean count bias','Pooled DER'],[[k,str(v['exact']),f"{v['mean_count_bias']:+.2f}",f"{100*v['DER']:.2f}%"] for k,v in x['conditions_by_profile'].items()])
        r.p(f"Each preexisting local model was evaluated on the first 220 seconds of each scene, or the entire shorter recording. The 24 conditions underwent an independent NIST time-component check. Maximum discrepancy was {x['max_nist_difference_seconds']:.7f} s. Each roster has a single scene. This is a diagnostic with a known acoustic clock and separate model training. There is insufficient replication to estimate a speaker-count trend.")
        train=M/'beyond_der_pretraining_native_pilot/completion.json'
        if train.exists():
            pilot=load(train)
            r.p(f"A separate EEND-TA training process completed {pilot['steps_completed']} BF16 updates with global batch {pilot['global_batch']}, 220-second crops and a 100,000-step Noam warmup. The shared inference loader restored every parameter exactly. This checks the optimizer and checkpoint interface. Convergence and the paper's 2.5-million-update pretraining remain unverified.")
    for label in ['first12','pre_reset36','whole']:
        gain=M/('phasecoder_rsl_test/gain_'+label)/'summary.json'
        if gain.is_file():
            d=load(gain)
            r.flow.append(PageBreak());r.h('Matched localization recovery and damage under common gain')
            r.p(f"On {d['recordings']} original RSL test recordings, {d['frames']:,} identical active 250 ms frames were evaluated twice. A common gain across physical microphones made {d['gained']} previously incorrect directions correct and lost {d['lost']} previously correct directions. Accuracy within 10 degrees changed by {100*d['delta_accuracy']:+.2f} percentage points. The paired recording bootstrap interval spans {100*d['paired_recording_bootstrap_CI95'][0]:.2f} to {100*d['paired_recording_bootstrap_CI95'][1]:.2f} points. Abstentions changed from {d['raw_abstention']} to {d['scaled_abstention']}.")
            r.p('These transitions use the same audio, reference direction, original checkpoint and frozen signed-bin decoder. Common gain preserves microphone phase differences. Static sources, repeated room conditions, the local activity detector and unresolved author level normalization limit generalization to moving or overlapping speakers.')
            r.fig('rsl_test_gain_transitions_'+label)
    q=M/'native_compute/summary.json'
    if q.exists():
        import csv
        with Path(load(q)['table']).open() as f:items=list(csv.DictReader(f))
        r.flow.append(PageBreak());r.h('Compute profiles on actual stimuli')
        r.table(['Path','Device','Input','Counted GFLOPs','Measured RTF','GPU MiB'],[[i['component'],i['device'],i['input'].replace('Complete LOCATA two-source recording, 4 channels, one 400-step trial','LOCATA, 400 steps'),f"{float(i['GFLOPs']):,.2f}",f"{float(i['measured_RTF']):.4f}",f"{float(i['peak_GPU_MiB']):.1f}" if i['peak_GPU_MiB'] else '—'] for i in items if i['GFLOPs'] and (i['device']=='cuda' or i['component']=='PhaseCoder')])
        r.p('PyTorch counts cover its registered operator formulas. The operation ledger explicitly inventories omitted kernels, including nonlinearities and FFTs. PhaseCoder uses the XLA compiler cost estimate for the original JAX feature and model graph. Allocated CUDA memory excludes external library pools. The input durations, tasks and counting backends differ. Measurements were made with concurrent system load and cannot supply an isolated end-to-end scheduling comparison.')
        a=M/'native_compute/arraydps_repeatability.json'
        if a.is_file():
            runs=load(a)
            z=next(x for x in runs['comparisons'] if (x['left'],x['right'])==('native_repeat_1','native_repeat_2'))
            ref=[abs(v['correlation']) for v in z['source_matches'] if v['output']=='reference']
            r.p(f"Two fresh uninstrumented ArrayDPS runs used the same original recording, model, seed and 400 steps. The two matched reference-image source correlations were {ref[0]:.3f} and {ref[1]:.3f} after removing gain and optimizing permutation. The operation count describes the instrumented run. Runtime describes its separately identified native counterpart. The experiment does not establish the numerical cause.")
        d=M/'native_compute/deterministic_backend/summary.json'
        if d.exists():
            z=load(d)
            if z['status']=='two_deterministic_backend_runs_completed':
                r.p('A separate backend repeat enabled deterministic PyTorch/cuDNN execution and the cuBLAS deterministic workspace. The decoded float32 samples across all four original output streams were '+('bitwise identical.' if z['sample_bitwise_equal'] else 'different.')+' Container hashes also include non-audio RIFF metadata.')
    for cohort in ['first32','whole']:
        bounds=M/'replay_matched_actions'/cohort/'bounds/summary.json'
        if bounds.is_file():
            b=load(bounds);d=load(bounds.parent.parent/'summary.json');chosen=[v for v in b['conditions'] if v['clock_s']==.03 and v['overlap']]
            r.flow.append(PageBreak());r.h('Exact lexical recovery with uncertain word boundaries')
            r.p(f"On {d['recordings']} real four-channel recordings in {d['registered_dialogues']} registered dialogues, {d['verified_target_instances']} source-verified utterance placements had original reference words. Raw and target hypotheses used the same full Whisper Large-v3 decoder. The primary clock translates original playback boundaries by 30 ms. We retain both the frozen segment-midpoint rule and bounds on exact recognition allowing any order-preserving assignment of boundary words. Complete interior ASR segments retain every word.")
            r.table(['Overlapping instances','Action','Certain–possible recoveries','Certain–possible damages'],[[str(v['instances']),v['action'],f"{v['guaranteed_gain']}–{v['possible_gain']}",f"{v['guaranteed_damage']}–{v['possible_damage']}"] for v in chosen])
            r.fig('replay_word_recovery_damage_'+cohort)
            if cohort=='first32' and (M/'replay_matched_actions/first32/qualitative_cases.json').is_file():
                r.fig('replay_verified_word_cases')
            r.p('Each bar uses the matched subset with unambiguous boundaries. A denominator of one cannot estimate population risk. The table also covers instances with ambiguous boundaries. Its ranges express temporal ambiguity. Speaker recurrence, repeated placements, target directions supplied and partial source verification limit generalization.')
    q=M/'patse_replay_geometric/full_streamed/summary.json'
    if q.exists():
        d=load(q)
        r.h('Registered replay cohort with physical phase conditioning',2)
        r.p(f"All {d['recordings']} original replay recordings and {d['target_rows']} targets have physical Eq. 7 results under the fitted array pose. With the same 28-update checkpoint and Whisper/Silero decoding, attributed WER is {100*d['attributed_WER']:.2f}% and cpWER is {100*d['cpWER']:.2f}%. Calibration speakers are disjoint. The single-output raw control shares every source recording.")
        r.fig('replay_geometric_target_WER')
        if (q.parent/'target_angle_summary.json').exists():r.fig('replay_geometric_nearest_angle')
    sroot=M/'spatialnet_thousand_updates_libricss'
    authors=M/'spatialnet_author_demos/summary.json'
    if authors.exists():
        v=load(authors);r.flow.append(PageBreak());r.h('Word recognition on the SpatialNet authors’ published outputs')
        r.p(f"The lab’s 110 public WAVs include a seven-channel mix and four trained output tracks for each of ten LibriCSS examples. All {v['anchor_examples']} mixtures matched one original utterance across the full sample clock and each microphone. The weakest quarter-by-channel correlation was {v['worst_quarter_correlation']:.7f}. A further {v['extra_verified']} complete secondary utterance was verified within a mixture. Published tracks were decoded with the original LibriCSS BLSTM and Kaldi.")
        sel=[x for x in v['scopes'] if x['scope']=='author_anchor' and x['split']=='test']
        by={x['action']:x for x in sel}
        r.table(['Output and choice','Examples','Words','Edit errors','WER','New / lost exact vs. demo mix'],[
            [label,x['utterances'],x['words'],x['errors'],f"{100*x['WER']:.2f}%",f"{x['newly_exact']} / {x['lost_exact']}"]
            for name,label in [('original_raw','Original mix'),('author_raw','Published mix'),('local_oracle','1,000-update Small, oracle'),('small_oracle','Published Small, oracle'),('large_oracle','Published Large, oracle'),('small_margin','Published Small, sentence margin'),('large_margin','Published Large, sentence margin')] if (x:=by.get(name))])
        r.fig('spatialnet_published_stream_recognition')
        att=authors.parent/'attribution.json'
        if att.exists():
            records=[z for z in load(att)['results'] if z['split']=='test']
            r.table(['Size','Margin selects other output','Switches with more word errors','Switches with other-speaker phrase','Other-only phrases, margin / oracle'],[
                [z['model'],z['changed_streams'],z['worsened_edits'],z['switched_with_extra_errors_and_other_exclusive'],
                 f"{z['selected_other_exclusive']} / {z['oracle_other_exclusive']}"] for z in records])
            r.p('An other-only phrase is a sequence of four decoded words absent from the complete target reference and present in the transcript of another speaker whose utterance overlaps the anchor. The supporting words lack independent timestamps inside partially overlapping utterances. Phrase matches provide evidence of speaker-content competition within these examples.')
        r.p('Nine test anchors and one development anchor all come from the highest nominal overlap condition. The authors selected the examples. Trained-system output files support this direct rescoring. The released audio does not expose the inference checkpoint, exact processing time or performance on unselected recordings.')
    verification=M/'spatialnet_demo_verification/summary.json'
    if verification.exists():
        v=load(verification)
        x=[r for r in v['cohorts'] if r['scope']=='author_anchor' and r['split']=='test']
        r.flow.append(PageBreak());r.h('Acoustic verification of the target output on published recordings')
        r.table(['Model','Voice comparison','Words','Edits','ASR margin edits','Reference choice edits','Raw fallbacks'],
            [[z['method'],'mixture' if z['guide']=='author_raw' else 'earlier enrollment',z['words'],z['errors'],z['margin_errors'],z['oracle_errors'],z['bypassed']] for z in x])
        r.fig('spatialnet_published_target_verification')
        r.p('The frozen SpeechBrain VoxCeleb ECAPA-TDNN received mono waveforms and no recognition hypotheses. One choice used the raw mixture at the supplied target interval. The other was given the target speaker and two seconds of earlier isolated speech from a separate source utterance, when available. With no enrollment the latter returned the raw channel. Both score ledgers were sealed before joining transcripts.')
        r.p('All nine test anchors are from seven parent sessions. Shorter or quieter concurrent speakers may be disfavored by similarity to the mixture. The two original trained models could only be tested on the released demonstrations. This exploratory result conditions on author-selected targets and previously inspected ASR performance.')
    for name in ['first','all']:
        lexical=M/'spatialnet_transcript_consistency'/name/'summary.json'
        if lexical.exists():
            v=load(lexical)['conditions']['all']
            r.h('Transcript consistency on '+str(v['n'])+' LibriCSS test utterances',2)
            r.p(f"At 1,000 optimizer updates the same raw and separated BLSTM/Kaldi transcripts gave {v['raw_errors']} raw word edits, {v['fixed_errors']} fixed stream-zero edits, {v['selected_errors']} edits when choosing the most similar transcript to the raw channel, and {v['oracle_errors']} edits when the reference selected the stream. There were {v['reference_words']:,} target words and {v['tied_evidence']} ties in the transcript agreement rule. The policy produced {v['new_exact']} newly exact utterances and damaged {v['damaged_exact']} previously exact utterances. Among-stream agreement uses no reference words. It sees the original utterance boundaries. Per-utterance decisions and separate cause/condition tables are in spatialnet_transcript_consistency/{name}.")
            if name=='all':r.fig('spatialnet_full_transcript_consistency')
    for name in ['first','all']:
        voice=M/'spatialnet_corpus_voice_choice'/name/'summary.json'
        if voice.exists():
            v=load(voice);x=v['conditions']['all'];e=v['conditions'].get('eligible development enrollment')
            r.h('Voice-based output selection on '+str(x['n'])+' test utterances',2)
            r.table(['Selection rule','All word edits','Newly exact','Previously exact lost'],[
                [label,x[k+'_errors'],x[k+'_new_exact'],x[k+'_damaged_exact']] for k,label in [('mixture','Current raw voice'),('enrollment','Development voice or raw bypass'),('lexical','Raw transcript similarity')]])
            r.p(f"Every float in each reconstructed two-stream signal matched its original decoder input by SHA256. The {x['n']:,} supplied utterances had {x['reference_words']:,} words, {x['raw_errors']:,} raw edits and {x['reference_choice']:,} edits with reference-guided assignment. For {x['enrolled']:,} utterances a known target speaker had an independent two-second development enrollment whose source ID was absent from the entire test set. The enrollment condition bypassed the others. Acoustic comparison used {v['cpu_seconds']:.1f} shared-stage CPU seconds. Separation and ASR have additional measured costs.")
            if e:r.p(f"On exactly the {e['n']:,} enrollment-eligible utterances, raw, mixture-voice, development-voice and reference-best edits were {e['raw_errors']:,}, {e['mixture_errors']:,}, {e['enrollment_errors']:,} and {e['reference_choice']:,}. Label availability and local training duration limit interpretation.")
            if name=='all':r.fig('spatialnet_full_acoustic_verification')
    ramc_original=M/'ramc_official_member_identity/complete.json'
    if ramc_original.exists():
        matched=load(ramc_original)
        r.h('Publisher verification of the Mandarin test redistribution',2)
        r.p(f"The full {matched['compressed_bytes']:,}-byte OpenSLR distribution was decompressed to the gzip checksum. All {len(matched['original_audio_sha256'])} test audio files and {len(matched['original_transcript_sha256'])} transcripts are byte-identical to the frozen test-only release used to score 129 recording/model combinations. These comparisons verify source identity independently of the model inference. The original object SHA256 is {matched['archive_sha256']}.")
    for split in ['dev','test']:
        timed=M/'notsofar_timed_asr'/split/'summary.json'
        if timed.exists():
            v=load(timed);org=M/'notsofar_organizer_asr'/split/'summary.json'
            native={(q['profile'],q['metric']):q for q in load(org)['conditions']} if org.exists() else {}
            tracked={(q['profile'],q['metric']):q for q in v['conditions']}
            r.flow.append(PageBreak());r.h('Time-constrained word recognition on NOTSOFAR '+split+' meetings')
            r.p(f"{v['meetings']} meetings used one recorded microphone and the frozen cross-corpus BLSTM/Kaldi recognizer. Its timed best path matched the independently retained word transcript for every chunk. The diarizers received the same microphone recording. Every recognized token was retained for each assignment. The control with reference activity sees annotated speaker identities and times. Native ASR and alignment used {v['asr_seconds']:.1f} CPU wall seconds over {v['audio_seconds']/3600:.2f} hours of audio.")
            data=[]
            for name in v['profiles']:
                c=tracked[name,'cpWER'];t=tracked[name,'tcpWER'];o=native.get((name,'tcpWER'))
                data.append([name,c['words'],f"{100*c['rate']:.2f}%",f"{100*t['rate']:.2f}%",f"{100*o['rate']:.2f}%" if o else 'pending'])
            r.table(['Assignment','Timed reference words','cpWER','Timed tcpWER','Organizer tcpWER'],data)
            r.p('The timed analysis uses actual reference word intervals with the CHiME8 normalizer applied per token. The organizer column uses the unchanged NOTSOFAR calc_wer with all original turn text, its normalizer and a five-second collar. The two denominators may differ. Some normalized tokens share the same interval. Three lexical test turns have no official word times. Per-utterance word coverage, insertions, assignments and scoring receipts are retained. The local recognizer and single-device selection limit comparisons with official challenge systems.')
            if split=='test':r.fig('notsofar_word_attribution')
    nwords=M/'notsofar_word_failure/summary.json'
    epoch=M/'spatialnet_full_source_recovery/epoch_001.json'
    if epoch.is_file():
        e=load(epoch);v=load(epoch.parent/'validation_001.json')
        r.h('First complete SpatialNet training epoch and original development ASR',2)
        r.p(f"Small completed {e['updates']:,} updates with two original-simulator mixtures per batch. The mean training loss was {e['mean_training_loss']:.4f}. The complete session0 original ASR scored {v['utterances']} utterances and {v['reference_words']:,} reference words at {100*v['WER']:.2f}% WER under the corrected development-minimum decoder grid. This is one epoch in a local reproduction on the full source inventory. The paper does not report its LibriCSS stopping epoch.")
    test_one=epoch.parent/'test_epoch_001/completion.json'
    if test_one.is_file():
        v=load(test_one); r.h('Original LibriCSS test ASR after one complete SpatialNet epoch',2)
        r.p(f"The same preselected epoch was scored on all {v['utterances']:,} native test utterances from {v['recordings']} recordings. Development fixed the model-specific and common raw-channel decoder settings before test decoding. Oracle stream assignment and release-provided utterance boundaries apply to both scores.")
        r.table(['Development setting','Reference words','Word errors','WER'],[[k,g['reference_words'],g['word_errors'],f"{100*g['WER']:.2f}%"] for k,g in v['results'].items()])
    dev_spatial=[M/'spatialnet_intermediate_dev'/str(k)/'summary.json' for k in (1000,2100)]
    completed_dev=[load(f) for f in dev_spatial if f.is_file()]
    if completed_dev:
        r.flow.append(PageBreak());r.h('Intermediate SpatialNet checkpoints on the complete original LibriCSS development session')
        r.p('All six original recording conditions from session0 use their released utterance boundaries, seven microphone channels and the same raw-development language-model setting. Every local checkpoint is matched to its saved training protocol. Separation and original BLSTM/Kaldi decoding run on the CPU. The separated score permits a reference-based choice of output stream.')
        r.table(['Updates','Turns','Reference words','Raw WER','Two-stream WER','Fully recovered','Damaged'],[
            [v['update'],v['utterances'],v['reference_words'],f"{100*v['raw_WER']:.2f}%",f"{100*v['WER']:.2f}%",v['exact_recoveries'],v['exact_damage']] for v in completed_dev])
        r.p('These checkpoints come from intermediate training updates. Session0 is one independent development session, with six recording conditions. Original utterance hypotheses, per-stream errors and checksums are saved for every batch.')
        condition_dir=M/'spatialnet_intermediate_dev'
        condition=condition_dir/'condition_paired/summary.json'
        if not condition.is_file():condition=condition_dir/'condition_2100/summary.json'
        if condition.is_file():
            c=load(condition)
            r.fig(c['figure'])
            r.p("All conditions use the same raw-development decoder settings. Each overlap condition is one recording of the same parent session. The condition and utterance tables preserve reference-word denominators and counts of previously correct utterances lost.")
            if c['paired']:
                z=c['paired']
                r.p(f"Between 1,000 and 2,100 updates, {z['fewer_word_edits']} utterances had fewer word edits and {z['more_word_edits']} had more. There were {z['later_new_exact']} newly exact and {z['earlier_exact_lost']} previously exact utterances lost. Selecting the lower edit count separately for every utterance after seeing its reference would avoid another {z['neither_single_checkpoint_minimum_edits']} edits relative to the stronger fixed checkpoint on this development session.")
    support=Path('results/failure_analysis/notsofar_nsd_support/summary.json')
    if support.is_file():
        d=load(support);r.flow.append(PageBreak());r.h('Where reference speakers lose access to the decoder')
        r.p('For each initial miss, intersect its exact scoring interval with the 10 ms frames on which the corresponding estimated identity was selected. Replay original posterior thresholding on each device. A response with less than half a turn of available frames cannot pass the registered 50% activity criterion.')
        r.table(['Outcome','All turn/device instances','Without overlap','With overlap'],[
            [reason,*[next(row['turn_devices'] for row in d['stats'] if row['condition']==c and row['reason']==reason)
            for c in ('All','Without overlap','With overlap')]] for reason in dict.fromkeys(v['reason'] for v in d['stats'])])
        r.fig(d['figure'])
    cross=Path('results/recovery_oracle/notsofar_sc_array/summary.json')
    if cross.is_file():
        d=load(cross);r.flow.append(PageBreak());r.h('Missed-turn recovery across two physical arrays')
        r.p(f"The same {d['turns']:,} reference turns in {d['meetings']} meetings are scored against the Plaza spectral-clustering identities. The Rockfall arrays use predicted cluster overlap to associate their streams with Plaza. Both captures use one physical channel. Alternative actions can also use the released DCF neural diarizer.")
        r.table(['Action','Recovered','Unique','Previously covered, now lost'],[[v['action'],v['recovered'],v['uniquely_recovered'],v['damaged']] for v in d['actions']])
        r.fig(d['figure'])
        r.p(f"Per-turn reference-based action selection covers {d['oracle']:,} of {d['missed']:,} initial misses. The best single action covers {d['best_fixed']:,}. Choosing an action using the correct answer gives an offline upper bound. Its score assumes access to both captures, and its cost does not represent an online selector.")
    full_init=Path('results/failure_analysis/notsofar_initializer_full/summary.json')
    if full_init.is_file():
        d=load(full_init);r.flow.append(PageBreak());r.h('Diarization refinement on all 160 official challenge arrays')
        r.p('All 80 meetings contribute two original microphone arrays. On channel zero of each array, the native spectral clustering output supplies estimated enrollment to the available NSD checkpoint. All predicted activity intervals were scored against the same original references with no collar and overlap included. The native interval totals agreed with NIST scoring on every recording.')
        r.table(['System','DER','Miss','False alarm','Confusion','Mean device JER'],[
            [v['action'],*[f"{100*v[k]:.2f}%" for k in ['DER','miss_seconds','false_alarm_seconds','confusion_seconds','mean_device_JER']]] for v in d['scores']])
        r.fig(d['figure'])
        r.table(['Reference activity','Misses before','Recovered, fixed ID','Covered before','Damaged, fixed ID'],[
            [v['scope'],v['initially_missed'],v['recovered'],v['previously_covered'],v['damaged']] for v in d['activity']])
        r.p('The fixed-identity counts use the original clustering-to-reference association for both outputs. Each utterance can appear on two physical devices. The released initialization checkpoint and transfer corpus differ from the trained MCA study.')
    if nwords.exists():
        v=load(nwords);z=next(x for x in v['upper_bounds'] if x['condition']=='all')
        r.h('How many missing words can a speaker-assignment change appear to recover?',2)
        r.p(f"Among {v['utterances']:,} eligible reference utterances, {z['baseline_incomplete']:,} had at least one missing or substituted reference word under the local decoupled TA. The best single local activity profile restored all reference words in {z['best_fixed']:,} of these turns. The profile union covered {z['union']:,}. Every candidate starts with identical recognized words and the full-session reference permutation for its own profile is available during scoring. This measures attribution sensitivity. Insertions remain in separate time-stamped records and do not contribute to the coverage indicator.")
        r.fig('notsofar_identity_word_coverage')
    fixed_words=Path('results/recovery_oracle/notsofar_fixed_word_identity/summary.json')
    if fixed_words.is_file():
        d=load(fixed_words);r.flow.append(PageBreak());r.h('Unassigned words and the meaning of speaker recovery')
        r.p(f"The four local diarizers saw the same {d['meetings']} recordings. The ASR path and every recognized word time were identical. The anchored rule preserves the baseline lexical permutation and links each alternative stream to the original predictions by maximum positive activity overlap. The assigned-only rule additionally withholds speaker credit from words that overlap no estimated track.")
        r.table(['Scoring rule','Initially covered','Initially incomplete','Best fixed gains','Union gains'],[
            [v['rule'],v['initially_covered'],v['initially_incomplete'],v['best_fixed'],v['union']] for v in d['rules']])
        r.fig(d['figure'])
        r.p('All baseline word errors and all baseline per-turn indicators under the anchored rule reproduced the independent native timed-word scorer. A gain means all reference words in the turn are correctly aligned under this rule. Insertions have a separate time-stamped ledger. Session-wide identity links use future audio. Removing the fallback ID changes the initial set of covered turns.')
    timing=M/'spatialnet_training_timing/summary.json'
    if timing.is_file():
        d=load(timing);w=d['groups'][0];q=w['seconds_per_update_p10_p50_p90']
        r.h('Observed SpatialNet training throughput',2)
        r.p(f"A single uninterrupted Small training process completed {w['updates']:,} optimizer updates in {w['wall_seconds']/60:.2f} minutes between logged steps {w['first_update']} and {w['last_update']}. Across {w['intervals']} successive 20-step intervals, the median was {q[1]:.2f} seconds per update, with 10th and 90th percentiles of {q[0]:.2f} and {q[2]:.2f}. Timing includes source access, mixture simulation, backpropagation and intermediate checkpointing. The local Large checkpoint has eight updates and no corresponding steady-state interval. The published LibriCSS stopping epoch and training duration remain unverified.")
    sr=M/'spatialnet_author_reverb/summary.json'
    if sr.exists():
        x=load(sr);by={(z['room'],z['action']):z for z in x['results']}
        r.flow.append(PageBreak());r.h('Dereverberation on original SpatialNet demonstration speech')
        r.table(['Condition','Public recordings','Raw SRMR','WPE','WPD','SpatialNet-Small','SpatialNet-Large'],[
            [room,5,*[f"{by[room,kind]['mean']:.2f}" for kind in ['unp','wpe','wpd','small','large']]] for room in ['near','far']])
        r.fig('spatialnet_published_reverb')
        r.p(f"All {x['source_files']} single-channel public output files were scored at their native 16 kHz. The open source SRMR implementation by the metric authors matched its MATLAB reference to 1e-8. Against the original organizer’s ten 8 kHz validation inputs converted to 16 kHz, the largest absolute difference from the challenge answer sheet was {x['challenge_max_abs_difference']:.4f}. These are reference-free SRMR values on selected outputs. The model’s multichannel input and dry speech references for these ten real recordings are unavailable on the demonstration page.")
    match=M/'notsofar_matched_extractors/summary.json'
    if match.exists():
        v=load(match);r.flow.append(PageBreak());r.h('Acoustic recovery on the same validation source images')
        r.p('Five three-second validation crops from three independent NOTSOFAR simulation scenes contain at least two active sources each. Raw, processed and direct/early target speech share microphone zero, 8 kHz bandwidth and the exact scored interval. The fixed choices used the released 400-step blind prior, a six-update MC separator with MVDR and the 1,000-update two-stream SpatialNet.')
        r.table(['Cohort / threshold','Sources','ArrayDPS 4','ArrayDPS 7','MCA','SpatialNet','Union'],[
            [row['scope']+' / '+str(row['threshold_dB'])+' dB',row['n'],*[row['success'][a] for a in v['actions']],row['any']]
            for row in v['results'] if row['scope'] in ('all','all_systems_emit')])
        r.fig('notsofar_matched_extractor_sources')
        r.p('MCA received time-varying source activity, whereas ArrayDPS received the active source count. Blind-system scores use one-to-one reference assignment for analysis. Three sources have no independent SpatialNet output on account of its two-stream capacity. The seven-microphone ArrayDPS invocation extends the microphone conditions tested in the paper. A positive SI-SDR change establishes acoustic improvement on that source image. No words or missed speaker identities are inferred from it.')
    if (sroot/'first/summary.json').exists():
        v=load(sroot/'first/summary.json');r.flow.append(PageBreak());r.h('Original word recognition as SpatialNet training progresses')
        r.table(['Updates','Words','Raw WER','Separated WER','Recovered exact','Newly damaged'],[
            [row['update'],row['words'],f"{100*row['raw_WER']:.2f}%",f"{100*row['separated_WER']:.2f}%",row['newly_exact'],row['newly_damaged']] for row in v['matched_learning']])
        r.fig('spatialnet_partial_learning')
        r.p('The three checkpoints share the same training trajectory. Raw and separated speech pass through the original BLSTM and Kaldi decoder. Each comparison takes the reference-best of the two separator outputs. The training recipe contains one million planned updates. These measurements establish how an early conclusion changes with training on these utterances.')
    if (sroot/'all/summary.json').exists():
        v=load(sroot/'all/summary.json');r.h('Every supplied LibriCSS test utterance at 1,000 updates',2)
        groups=['all','source absent from dev','source repeated from dev','initial SC miss','initial SC miss and source absent from dev']
        r.table(['Condition','Utterances','Words','Raw WER','Separated WER','New exact','Lost exact'],[
           [group,x['utterances'],x['words'],f"{100*x['raw_WER']:.2f}%",f"{100*x['separated_WER']:.2f}%",x['newly_exact'],x['newly_damaged']]
           for group in groups if (x:=v['conditions'].get(group))])
        r.p(f"The original speaker-activity initializer defines its own 301 misses. The ASR here receives the correct boundaries for every utterance, including those misses. Exact word recovery in this table is conditional on having those boundaries. The combined separation/decoder group wall time was {v['stage_seconds']:.1f} s and the peak tracked PyTorch GPU allocation was {v['peak_torch_bytes']/2**20:.0f} MiB. The same recording can have overlapping utterance inputs.")
    paired=[load(path) for path in sorted((M/'replay_steering_choice').glob('*/summary.json'))]
    if paired:
        r.flow.append(PageBreak());r.h('Steering choice under the same word references and time budget')
        r.p('Each row uses all four placements of every included source dialogue. The two actions use identical checkpoint weights, target rosters and decoding settings. The no-action choice preserves the same raw transcript. Counts across the overlap rows form a partition. The pooled row, when present, contains those same recordings.')
        r.table(['Overlap (%)','Dialogues','Words','Raw cpWER','Empirical delay','Eq. 7 geometry','Paired difference, 95% (pp)'],[
            [v['condition'],v['dialogues'],f"{v['reference_words']:,}",*[f"{100*v[k]:.2f}%" for k in ['raw_cpWER','empirical_cpWER','geometry_cpWER']],
             ' to '.join(f'{100*k:+.2f}' for k in v['delta_geometry_minus_empirical_CI95'])] for v in paired])
        sample=next((v for v in paired if v['condition']=='all'),next(v for v in paired if v['condition']=='75-100'))
        oracle={i['method']:i for i in sample['full_budget']};solo=max(oracle[k]['saved_errors'] for k in ['Oracle empirical','Oracle geometry'])
        r.p(f"Across {sample['dialogues']} dialogues ({sample['condition']} overlap), allowing both steering actions plus bypass saved {oracle['Oracle both']['saved_errors']} raw word edits. The better single steering action with reference-based bypass saved {solo}. Their difference of {oracle['Oracle both']['saved_errors']-solo} edits measures the extra value of choosing between steering methods after already allowing bypass. Ordering uses measured per-recording stage time rounded up to 0.1 seconds. Initial direction estimation, startup and the cost of obtaining ground truth are outside the replay.")
        r.fig('replay_steering_budget_'+sample['condition'].replace('-','_'))
        lex=sample['lexical']
        r.p(f"The three-way common boundary rule admitted {lex['clear']} of {lex['verified']} source-verified utterance placements. Among {lex['initially_inexact']} initially inexact cases, empirical steering alone recovered {lex['unique_empirical']}, geometry alone {lex['unique_geometry']}, and both recovered {lex['both']}. For the {lex['initially_exact']} initially exact cases, empirical steering damaged {lex['damaged_empirical']} and physical geometry damaged {lex['damaged_geometry']}. The recording-level cpWER analysis does not require source-utterance boundaries.")

    ablation=M/'spatialnet_representation_ablation'
    if (ablation/'figure.json').exists():
        d=load(ablation/'summary.json')
        cues={row['action']:row for row in d['acoustic']}
        probes={(row['representation'],row['readout']):row for row in d['probes']}
        r.flow.append(PageBreak());r.h('Which spatial cues support counting and separation?')
        r.p('A frozen 1,000-update Small model processed two three-second crops from each original NOTSOFAR simulation scene on seven microphones. We fitted linear count probes on three training scenes, then evaluated nine disjoint validation scenes. Paired reconstruction used microphone-zero direct and early images in crops containing at most two active sources.')
        r.table(['Intervention','Refit count accuracy','Fixed count accuracy','SI-SDR change vs intact'],[
            [key.replace('_',' '),f"{100*probes[key,'refit']['accuracy']:.2f}%",f"{100*probes[key,'same_full_readout']['accuracy']:.2f}%",f"{cues[key]['delta_vs_intact']:+.2f} dB"] for key in cues])
        r.fig('spatialnet_frozen_cue_ablation')
        r.p('Removing level differences lowered refitted count accuracy while improving mean SI-SDR against the intact checkpoint. The intact model still averaged a negative gain against raw microphone zero. The two outcomes have different reference sets. Effects are conditional on this training stage, this probe and these simulation scenes. Feature removal at inference changes the input distribution.')
    choice=M/'speaker_channel_choice/summary.json'
    if choice.exists():
        v=load(choice);r.flow.append(PageBreak());r.h('Does a channel subset favor a particular speaker?')
        r.p('The underlying 54 LibriCSS recordings and three full-recording subset runs are identical across rows. The earlier speaker-ID assignment and coverage thresholds remain fixed. Speaker choice is local to each recording. An earlier-turn analysis uses only turns ending before the current onset, but it still requires verified outcomes and ground-truth identities.')
        r.table(['Selection scope','Recovered / 301','Covered turns lost','Distinct runs','Charged run time (min)'],[
            [x['level'].replace('_',' '),x['recoveries'],x['damages'],x['recording_actions'],f"{x['offline_union_recording_cost_s']/60:.1f}"] for x in v['profiles']])
        r.fig('libricss_speaker_channel_choice')
        r.p(f"There were {v['speaker_recordings_with_misses']} speaker-recordings with an initial miss. Of these, {v['with_multiple_misses']} had at least two. In repeated-miss groups the number with a strictly best measured subset was {v['unique_leaders_repeated']}. Speakers in different recordings are separate units. These counts describe within-recording variation, not a persistent microphone preference for an individual.")
    priced=M/'speaker_channel_budget/summary.json'
    if priced.exists():
        v=load(priced);r.h('A common compute budget for sharing subset runs',2)
        r.p(f"At the largest registered budget the best fixed subset with oracle recording choice recovered {v['full_budget']['fixed']} initially missed turns. Allowing a different subset per recording recovered {v['full_budget']['dynamic']}. Allowing a distinct subset or bypass for each speaker in a recording recovered {v['full_budget']['recording_speaker']}, and utterance-level choice recovered {v['full_budget']['utterance']}. Every purchased full-recording action is charged once. Current and future reference outcomes are reserved for these analytical upper bounds.")
        r.fig('libricss_shared_subset_budget')
    prefix=M/'notsofar_verified_prefix/summary.json'
    if prefix.is_file():
        v=load(prefix);r.flow.append(PageBreak());r.h('Continuous word attribution on recovered NOTSOFAR meetings')
        r.p(f"All {v['meetings']} aligned and scored meetings present at the recovery-time audit contribute {v['turns']:,} annotated utterances. The same original Kaldi word hypotheses entered both reference conventions. Meeting-level confidence intervals reflect sampling across this processing-order prefix.")
        r.fig('notsofar_verified_word_scores')
        r.table(['Assignment','Previously uncovered turns now covered','Previously covered turns now lost'],[[n,a['gained'],a['lost']] for n,a in v['coverage'].items()])
        r.p('Coverage requires all reference words in a turn to match. The native ledgers keep insertions at their observed time. The reference-activity condition supplies reference timings and identities. Corpus-wide results use only the separate 129-meeting completion receipt.')
    acoustics=M/'notsofar_matched_acoustics/summary.json'
    if acoustics.is_file():
        v=load(acoustics)
        r.flow.append(PageBreak());r.h('Interference, noise and late reflections on matched targets')
        r.p(f"Released simulation components permit separate energy measurements for {v['targets']} targets from {v['scenes']} original scenes. Each energy ratio uses the target direct/early image and the identical scoring window at microphone zero. The vertical outcome compares seven and four microphones for the official sampler.")
        r.table(['Condition','Measured targets','Observed range','Descriptive rank correlation with 7 minus 4 mics'],[
            [z['condition'],z['valid_targets'],f"{z['range'][0]:.2f} to {z['range'][1]:.2f}",'Undefined' if z['descriptive_spearman'] is None else f"{z['descriptive_spearman']:.2f}"] for z in v['descriptors']])
        r.fig('notsofar_target_acoustic_conditions')
        r.p('The individual targets share source rooms and overlapping crops. These descriptive associations leave the causal effects of SNR, reverberation, geometry and sampler variability unresolved.')
    completed=M/'patse_full_dialogue_replay/summary.json'
    if completed.is_file():
        v=load(completed)
        r.flow.append(PageBreak());r.h('PATSE after one reconstructed room pass')
        r.p(f"The checkpoint selected by development loss after 3,000 training rooms and 360 development rooms was evaluated on {v['recordings']} original recordings, {v['sessions']} dialogues and {v['reference_words']:,} reference words across placements. Its cpWER was {100*v['cpWER']:.2f}% against {100*v['raw_single_output_cpWER']:.2f}% for the common raw stream. The reconstructed training mixture inventory and known target directions qualify this result.")
        r.fig('replay_full_room_patse_target_WER')
    teacher_data=M/'mca_reconstructed_teacher_corpus'
    if (teacher_data/'completion.json').is_file():
        v=load(teacher_data/'completion.json'); by_split={}
        for key,h in v['receipts'].items():
            s=load(teacher_data/key/'complete.json');row=by_split.setdefault(s['split'],[0,0.,0])
            row[0]+=1;row[1]+=s['synthetic_seconds'];row[2]+=s['windows']
        r.flow.append(PageBreak());r.h('Separately supervised NSD teacher for the adaptation experiment')
        r.p('Annotated solo-speech intervals from original NOTSOFAR arrays supply controlled speaker labels for a locally reconstructed teacher. The same source intervals and mixing offsets apply on every channel. Each session has native Kaldi features, actual speaker i-vectors and a stored simulation recipe. The teacher training recipe, training volume and initial checkpoint are local choices.')
        r.table(['Split','Meeting mixtures','Simulated hours','Eight-second windows'],[[k,x[0],f"{x[1]/3600:.3f}",x[2]] for k,x in by_split.items()])
        trained=M/'mca_reconstructed_teacher/completion.json'
        if trained.exists():
            h=load(trained)['history']
            r.table(['Epoch','Train BCE','Dev BCE','Model updates'],[[x['epoch'],f"{x['training']['BCE']:.5f}",f"{x['development']['BCE']:.5f}",x['training']['steps']] for x in h])
        for split in ('dev','test'):
            kd=M/'mca_five_epoch_local_teacher'/split
            file=kd/'summary.json' if (kd/'summary.json').exists() else kd/'first.json'
            if not file.is_file():continue
            run=load(file);summed={}
            for path in sorted(kd.glob('*/complete.json')):
                item=load(path)
                if item['session'] not in run['receipts']:continue
                for name,m in item['metrics'].items():
                    t=summed.setdefault(name,[0.,0.])
                    t[0]+=m['miss_seconds']+m['confusion_seconds']+m['false_alarm_seconds'];t[1]+=m['reference_speaker_seconds']
            r.table(['LibriCSS split','Adaptation sessions','Before DER','After DER'],[[split,run['recordings'],f"{100*summed['before'][0]/summed['before'][1]:.2f}%",f"{100*summed['after'][0]/summed['after'][1]:.2f}%"]])
            turns=kd/('failure_all' if file.name=='summary.json' else 'failure_first')/'summary.json'
            if turns.is_file():
                a=load(turns)
                r.p(f"With the original speaker-slot assignment fixed, adaptation recovered {a['recovered']} of {a['initial_misses']} initially missed turns and damaged {a['damaged']} of {a['covered_before']} initially covered turns. The {a['training_examples']:,} training windows took {a['training_s']:.1f} s and used at most {a['peak_gpu_bytes']/1024**3:.2f} GiB of allocated GPU memory. Training-only RTF was {a['training_only_RTF']:.3f}. The first development recording's final epoch briefly shared the GPU with a count probe; detailed scope is in the timing ledger.")
                components=turns.parent/'error_components.json'
                if components.is_file():
                    z=load(components)
                    r.p(f"Adaptation changed missed speaker time by {z['difference_pp']['miss_s']:+.2f} pp, false alarms by {z['difference_pp']['fa_s']:+.2f} pp and speaker confusion by {z['difference_pp']['confusion_s']:+.2f} pp. Each denominator is total reference speaker time.")
                    r.fig(z['figure'])
                conditions=turns.parent/'condition_effects.json'
                if conditions.is_file():
                    e=load(conditions)
                    r.p(f"Individual DER increased in {e['worsened']} of {e['recordings']} recordings. The median recording-level difference was {e['median_recording_delta_pp']:+.2f} percentage points. Each five-epoch optimizer ran for {e['lowest_training_s']:.1f}–{e['highest_training_s']:.1f} seconds.")
                    r.fig(e['figure'])
        r.p('Independent local optimization supplies soft targets for a qualified test of the published distillation equations. The author-trained teacher and independent RTM model are still unverified. Speaker priors and their discovery limits are inherited from the published single-channel precursor.')
    for n in (10,80):
        timing=M/'notsofar_native_whisper/test'/f'timing_{n}_meetings/summary.json'
        if timing.is_file():
            d=load(timing)
            r.h('Organizer ASR inference time on paired arrays',2)
            r.p(f"The original Whisper Large-v3 recognizer and word alignment took {d['observed_s']/3600:.2f} hours for {d['source_s']/3600:.2f} input hours on {d['devices']} devices from {n} meetings. The measured ASR real-time factor was {d['ASR_RTF']:.3f}. Peak GPU allocation was {d['peak_gpu_bytes']/1024**3:.2f} GiB. These times exclude target adaptation, checkpoint loading, queue waits and separated-stream recognition.")
            if n<80:r.p(f"At this prefix's measured throughput, the remaining {d['remaining_input_s']/3600:.2f} input hours would take {d['projected_remaining_s']/3600:.2f} ASR hours. The first ten meetings in roster order may differ from later meetings.")
    for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
        fold=M/'notsofar_device_adaptation'/cohort
        support=fold/'support.json'
        if support.is_file():
            d=load(support);rows=d['rows']
            r.flow.append(PageBreak());r.h('How much of a synthetic adaptation corpus provides full training windows?')
            r.p(f"Per-device Eq. 14 recipes generated {sum(z['rendered_hours'] for z in rows):.2f} audio hours across {len(rows)} original arrays ({cohort}). Mixtures long enough for the native eight-second window and representable as unscaled PCM16 accounted for {sum(z['eligible_hours'] for z in rows):.2f} hours. This depends on the declared segment grouping, the initial speaker inventory and the native clock. It does not identify the authors’ effective training duration.")
            r.fig(d['figure'])
            kd=fold/'KD.json'
            if kd.is_file():
                k=load(kd);a=k['rows'];den=sum(x['ref_s'] for x in a);words=sum(x['words'] for x in a)
                if words>0:
                    r.p(f"Full five-epoch adaptation completed on {len(a)} devices with usable windows. On {words:,} organizer reference words, tcpWER changed from {100*sum(x['before_errors'] for x in a)/words:.2f}% to {100*sum(x['after_errors'] for x in a)/words:.2f}%. DER changed from {100*sum(x['before_DER']*x['ref_s'] for x in a)/den:.2f}% to {100*sum(x['after_DER']*x['ref_s'] for x in a)/den:.2f}%. With the original speaker IDs fixed, {sum(x['recovered'] for x in a)} of {sum(x['misses'] for x in a)} initial misses were recovered and {sum(x['damaged'] for x in a)} of {sum(x['covered'] for x in a)} initially covered utterance/device instances were damaged.")
        f=M/'notsofar_channel_fusion'/cohort/'summary.json'
        if not f.is_file():continue
        d=load(f);pr={v['profile']:v for v in d['profiles']};zero=pr['ch_0'];full=pr['ch_0_1_2_3_4_5_6']
        r.flow.append(PageBreak());r.h('Native NSD channel averaging on physical NOTSOFAR microphones')
        r.p(f"On {d['devices']} devices in {d['meetings']} meetings ({cohort}), full-array averaging changed NIST-checked DER from {100*zero['DER']:.2f}% to {100*full['DER']:.2f}% and organizer tcpWER from {100*zero['tcpWER']:.2f}% to {100*full['tcpWER']:.2f}%. Speaker embeddings and filterbanks were extracted separately from each microphone. All variants retain the same channel-zero spectral-clustering prior and identical Whisper words. Under the original identity map, averaging recovered {full['recovered']} of {full['initially_missed']} initially missed utterance/device instances and damaged {full['damaged']} of {full['initially_covered']} previously covered instances. Device observations from a shared meeting have dependent references.")
        fs=f.parent/'figure.json'
        if fs.is_file():r.fig(load(fs)['figure'])
        paired=Path('results/recovery_oracle/notsofar_native_actions')/cohort
        if (paired/'figure.json').is_file():
            v=load(paired/'summary.json')
            a=next(c for c in v['actions'] if c['action']==v['dev_fixed'])
            r.flow.append(PageBreak());r.h('Which missed turns did each native processing action recover?')
            r.p(f"Across {v['unique_reference_turns']} distinct reference turns and {v['turn_instances']} turn/device instances ({cohort}), {v['initially_missed']} instances were missed by the initial diarizer. The development-selected {v['dev_fixed']} action recovered {a['recovered']} and damaged {a['damaged']} previously covered turns. Hindsight choice across all {len(v['actions'])} actions recovered {v['any_action']}. Of those, {v['any_with_all_ref_words_gained']} also newly covered every reference word on the correct speaker stream. Unmatched recognized words are retained with their own timestamps. The number of independent meetings is {v['meetings']}.")
            r.fig(load(paired/'figure.json')['figure'])
        separated=M/'notsofar_adapted_separation'/cohort/'summary.json'
        if separated.is_file():
            ds=load(separated);rs=ds['rows'];words=sum(z['reference_words'] for z in rs)
            if words:
                r.h('Recognizing the beamformed speaker streams')
                r.p(f"On {len(rs)} original devices, actual adaptive NSD probabilities conditioned the local three-second MC separator. Each estimated speaker stream passed through the cited MVDR and a new organizer Whisper Large-v3 decode. On {words:,} reference words, organizer tcpWER changed from {100*sum(z['raw_errors'] for z in rs)/words:.2f}% for raw microphone words assigned using adaptive NSD to {100*sum(z['enhanced_errors'] for z in rs)/words:.2f}% for recognized separated audio. Under fixed initial speaker identities, {sum(z['newly_all_words'] for z in rs)} turns newly covered all reference words and {sum(z['damaged_all_words'] for z in rs)} previously fully covered turns lost at least one. {sum(z['newly_all_words_on_initial_misses'] for z in rs)} initial diarization misses gained all reference words. The MC weights have six supervised updates on independent public simulation crops.")
        repeated=M/'notsofar_joint_checkpoint'/cohort/'summary.json'
        if repeated.is_file():
            comp=load(repeated);rr=comp['rows'];den=sum(q['words'] for q in rr)
            r.flow.append(PageBreak());r.h('Matched speaker-stream recognition after joint training')
            r.table(['Condition','Word errors','Reference words','Organizer tcpWER'],[[label,
                str(sum(q[k] for q in rr)),str(den),f"{100*sum(q[k] for q in rr)/den:.2f}%"]
                for label,k in [('Raw attributed mic.','raw_errors'),('Six updates','early_errors'),('Joint training','joint_errors')]])
            r.p(f"With unmodified estimated speaker windows on {comp['devices']} device(s) in {comp['meetings']} meeting(s), the early MC alone newly covered all words in {sum(q['unique_early'] for q in rr)} turns, the jointly trained MC alone in {sum(q['unique_joint'] for q in rr)}, and both in {sum(q['shared_gains'] for q in rr)}. A retrospective per-turn union covered {sum(q['oracle_gains'] for q in rr)}. Applying joint MC to all turns damaged {sum(q['raw_to_joint_damage'] for q in rr)} previously fully covered turns. Each stream received new recognition. Four versus eight attention heads and the different training and initialization conditions prevent attribution to optimizer updates alone.")
            if (repeated.parent/'figure.json').is_file():r.fig(load(repeated.parent/'figure.json')['figure'])
        risks=Path('results/failure_analysis/notsofar_separated_words')/cohort/'summary.json'
        if risks.is_file() and load(risks).get('figure'):
            v=load(risks);r.flow.append(PageBreak());r.h('Where did newly recognized extra words occur?')
            r.fig(v['figure'])
            for action,label in [('raw','Raw'),('enhanced','Separated')]:
                rr=[z for z in v['rows'] if z['action']==action and z['collar_s']==0]
                r.p(f"{label} input produced {sum(z['all_insertions'] for z in rr):,} unmatched words under the fixed speaker assignment. Of these, {sum(z['no_reference_speech'] for z in rr)} had midpoints outside all reference speech and {sum(z['other_stream_same_word'] for z in rr)} overlapped the same word on another speaker stream. These indicators have different denominators from official tcpWER errors and can overlap.")
            case=risks.parent/'case.json'
            if case.is_file() and load(case).get('figure'):
                r.flow.append(PageBreak());r.h('A previously correct turn after re-recognition');r.fig(load(case)['figure'])
        calibration=Path('results/failure_analysis/notsofar_word_consistency')/cohort/'summary.json'
        if calibration.is_file() and load(calibration).get('figure'):
            v=load(calibration);r.flow.append(PageBreak());r.h('Can waveform agreement identify extra words?')
            r.fig(v['figure'])
            r.p(f"On {v['scored_words']:,} scored tokens from {v['eligible_meetings']} eligible meeting(s), {v['insertions']:,} were fixed-identity insertions. Brier loss was {v['Brier']:.4f} for the acoustic model and {v['constant_dev_Brier']:.4f} for a constant development prevalence. At the frozen probability of 0.5, the model flagged {v['flagged_insertions']} insertions and {v['flagged_noninsertions']} other words. The comparison class includes correctly matched words and substitutions. Single-stream recordings have no interstream correlation. Development results reuse the fitting data.")
            available=calibration.parent/'available_streams.json'
            if available.is_file():
                s=load(available)
                r.p(f"In a post-hoc sensitivity check, silent competing outputs were omitted from the maximum when another competing output remained audible. All {s['original_policy_words_unchanged']:,} original probabilities matched. This scored {s['scored_words']:,} of {s['retained_words']:,} words with a Brier loss of {s['Brier']:.4f}, versus {s['constant_dev_Brier']:.4f} for the frozen constant.")
        wearer=Path('results/failure_analysis/notsofar_wearer_reference')/cohort/'summary.json'
        if wearer.is_file():
            v=load(wearer)
            r.flow.append(PageBreak());r.h('Independent personal microphones on the same recognized words')
            r.fig(v['figure'])
            r.p(f"Personal microphones were matched to utterances using the publisher’s wearer assignment. On {v['eligible']:,} of {v['records']:,} word/device instances from {v['meetings']} meeting(s), the raw and beamformed signals had measurable correlations with all candidate wearers. Each word’s acoustic support was measured at the recognized time and again two seconds later. The source table separates fixed-identity extra words from other decoded words, including substitutions. These microphones were reserved for offline analysis. Room bleed, clock offset and repeated speech qualify the association.")
    roster=Path('data_external/mca_joint_context/inventory/summary.json')
    if roster.is_file():
        manifest=load(roster)
        r.h('Inventory of the original NOTSOFAR simulation shards',2)
        r.table(['Split','Native archives','Distinct scenes','Audio hours at 16 kHz'],
                [[split,z['shards'],f"{z['scenes']:,}",f"{z['hours']:.2f}"] for split,z in manifest['splits'].items()])
        r.p(f"All {len(manifest['shard_receipts'])} TAR archives supplied their original utterances.map member. The two splits share {len(manifest['scene_ids_in_both_splits'])} scene IDs. Durations come from the archived sample counts. These figures describe the public train and validation release. The exact correspondence to the 1,000 plus approximately 700 simulation hours reported by Niu et al. is unresolved. The trained subset is reported separately.")
    near=Path('data_external/mca_near_field');room=M/'mca_near_field/first_room.json'
    if (near/'schedule.json').is_file() and room.is_file():
        schedules=load(near/'schedule.json');probe=load(room);src=load(near/'catalog.json')['sources']
        r.h('Near-field training sources and published room simulation',2)
        r.p(f"Across the original 72 training meetings, {len(src):,} annotated turns from {len(set(row['speaker_id'] for row in src))} wearers had no simultaneous annotated speaker. They cover {sum(row['number_of_samples'] for row in src)/(16000*3600):.3f} hours of distinct source segments. The author team’s native dynamics generated {schedules['rooms']:,} room schedules spanning {schedules['scheduled_hours']:.3f} hours by reusing those segments. Exact historical NF-Sim rosters and per-room seeds are unavailable.")
        for path in [room.parent/'round_0000.json',room.parent/'rendered_at_budget.json',room.parent/'rendered_all.json']:
            if path.is_file():probe=load(path)
        r.p(f"Verified waveform receipts currently cover {probe['rooms']:,} registered room(s), {probe['samples']/16000:,.2f} seconds. Every measured room has seven microphone channels and a synchronized early image for each speaker. The documented circular-array simulator provides synthetic directions. These directions do not label the source recordings.")
        if (near/'native_audio.json').is_file():
            d=load(near/'native_audio.json');r.p(f"All {d['wearer_files']} corresponding original training microphones passed full-file LFS verification before their {d['train_sources']:,} source clips were extracted and checked sample by sample.")
    rsl60=M/'phasecoder_rsl_test/recovered_first60/native_scores.json'
    if rsl60.is_file():
        z=load(rsl60);r.h('Frozen PhaseCoder heads on 60 native RSL test recordings',2)
        r.table(['Gain','Active frames','Azimuth abstentions','Acc@10°','Conditional MAE'],[[q['profile'],q['active_frames'],q['abstentions'],f"{100*q['signed_accuracy10']:.2f}%",f"{q['signed_conditional_MAE_deg']:.2f}°"] for q in z['profiles']])
        r.p('Raw PCM and a common gain across physical channels were scored on matched active windows. Acc@10 includes no-source predictions as errors; angular MAE covers non-abstaining windows. The two denominators answer different questions. This archive-order cohort and the local signed decoding convention are reported separately from the paper benchmark.')
    mcdev=M/'mcorec_development_diarization/summary.json'
    if mcdev.is_file():
        d=load(mcdev);r.flow.append(PageBreak());r.h('Mono MCoRec development recordings with timed references');r.fig(d['figure'])
        r.table(['Model','Meetings','DER','Mean session JER','First-stop MAE'],[[x['profile'],d['recordings'],f"{100*x['DER']:.2f}%",f"{100*x['mean_session_JER']:.2f}%",f"{x['first_stop_MAE']:.2f}"] for x in d['profiles']])
        if (mcdev.parent/'count_and_activity.json').is_file():r.fig(load(mcdev.parent/'count_and_activity.json')['figure'])
        r.p(f"All {d['conditions']} model-session combinations were checked independently with NIST md-eval. The native mono microphone was the only model input. For each mapped reference turn we separately recorded misses, reference overlap and confusion. These 25 development sessions contributed to checkpoint selection. Timed references were absent for the 67 official test sessions. Within the development scoring regions only 13 utterances across seven meetings had no overlap, compared with 8,522 overlapping utterances across 25 meetings. The no-overlap rate therefore has limited precision.")
    demo=M/'patse_author_activity/summary.json'
    if demo.is_file():
        d=load(demo);r.flow.append(PageBreak());r.h('Author-produced streams on the same English conversation');r.fig(d['figure'])
        r.p(f"The publisher released the four-channel mixture and {d['streams']} mono outputs for one TEIDAN excerpt. The same VAD was applied for {d['common_seconds']:.3f} seconds. The three PATSE outputs exactly reproduced the previous VAD boundaries. We preserved both the HTML speaker display name and the WAV filename slot because the page interchanges A and C. The excerpt has no independent reference transcript or speaker activity. Simultaneous detections can reflect true overlapping speech, leakage or segmentation error.")
    nf_eval=M/'mca_joint_near_field/source_evaluation.json'
    if nf_eval.is_file():
        v=load(nf_eval);t=load(nf_eval.parent/'training.json');q=v['contrast']
        r.flow.append(PageBreak());r.h('Effect of substituting near-field training rooms')
        r.fig(v['figure']);r.p(f"Both source rosters produced {t['updates']} joint optimizer updates with identical initialization, original validation features and oracle enrollment. Six of the twelve original training windows were replaced with equal-length seven-channel near-field rooms. Positive near-field activity came from organizer-timed words. Unlabeled gaps inside an annotated turn were excluded from loss. Across {v['targets']} held-out targets from {v['scenes']} scenes the SI-SDR contrast was {q['mean']:+.4f} dB (95% scene bootstrap {q['ci_low']:+.4f} to {q['ci_high']:+.4f}). The limited source pool and room substitution change speaker and acoustic diversity together.")
    joint=M/'mca_joint_original_crops/summary.json'
    measured_long=M/'mca_joint_long_context/source_evaluation.json'
    if measured_long.is_file():
        q=load(measured_long);v=load(measured_long.parent/'summary.json');pair=q['comparisons'][-1]
        r.flow.append(PageBreak());r.h('Joint separation training at both published window lengths')
        r.fig(q['figure'])
        r.p(f"Both branches completed 20 epochs and 240 updates on the same training roster. The longer branch used every 12.8-second window and propagated the mask loss through overlapping native NSD outputs. The minimum measured mask-to-activity gradient norm was {v['minimum_mask_to_nsd_gradient']:.3g}. At identical 12.8-second inference on {q['targets']} held-out target images, 12.8-second minus three-second training gave {pair['mean']:+.3f} dB SI-SDR (scene-bootstrap interval {pair['ci_low']:+.3f} to {pair['ci_high']:+.3f}). Longer contexts expose more speech per update. These local training branches share oracle enrollment.")
    if joint.is_file():
        v=load(joint);r.flow.append(PageBreak());r.h('Training the diarizer and multichannel separator together')
        r.p(f"The reconstructed NSD and three-slot MC Conformer completed {v['updates']} joint optimizer updates in {v['epochs']} epochs on {v['train_windows']} windows from the official simulation. The separation loss backpropagated through the predicted activity. The smallest recorded gradient norm for this path was {v['minimum_mask_to_activity_gradient']:.3g}. Across {v['validation_windows']} eligible held-out windows, mask MAE changed from {v['validation_before']['mask_mae']:.4f} to {v['validation_after']['mask_mae']:.4f} and activity BCE from {v['validation_before']['activity_bce']:.4f} to {v['validation_after']['activity_bce']:.4f}. Enrollment uses source-isolated original speech and a reference-based prior. This small-corpus experiment and the six-update separator used in the separate meeting ASR study have different weights.")
        acoustics=joint.parent/'source_evaluation.json'
        if acoustics.is_file():r.fig(load(acoustics)['figure'])
    for phase in ['all','available_pair']:
        ami=M/'beyond_der_ami_eda'/phase/'summary.json'
        if not ami.exists():continue
        d=load(ami);r.flow.append(PageBreak());r.h('EEND-EDA on the paired original AMI microphones')
        r.table(['Input','Meetings','TA DER','EDA DER','TA count MAE','EDA count MAE'],
                [[z['channel'],z['meetings'],f"{100*z['TA_DER']:.2f}%",f"{100*z['EDA_DER']:.2f}%",f"{z['TA_count_MAE']:.2f}",f"{z['EDA_count_MAE']:.2f}"] for z in d['rows']])
        r.p('The two local 150-epoch models were compared on identical publisher audio and RTTM turns. Each acoustic input used a full-session forward pass, an estimated first-stop count, overlap-inclusive scoring and an independent NIST check. The same EDA frame-permutation seed was used for both microphones. The initial cohort was selected by local audio availability. The full roster covers four AMI meeting series.')
        break
    decomp=Path('results/failure_analysis/beyond_der_ami_concurrency/summary.json')
    if decomp.is_file():
        q=load(decomp);r.h('When did AMI false alarms occur?',2);r.fig(q['figure'])
        r.p(f"Each of the {q['model_recordings']} native meeting, microphone and model combinations was split at every reference and prediction boundary in the original scoring region. Summing the attributed speaker time separately for misses, false alarms and confusion reproduces the native scores. A surplus prediction during solo speech adds a false-alarm speaker second even when it overlaps a correctly identified speaker.")
    large=M/'spatialnet_large_eight_updates/summary.json'
    if large.is_file():
        d=load(large);r.flow.append(PageBreak());r.h('Equal-update Small and Large on the same 54 utterances')
        r.p(f"The released Large and Small modules each received eight native full-pool optimizer updates. The same original BLSTM/Kaldi decoded their outputs at the frozen development setting. On {d['reference_words']:,} words from nine parent sessions, raw WER was {100*d['raw_WER']:.2f}%, Small WER was {100*d['small_WER']:.2f}% and Large WER was {100*d['large_WER']:.2f}%. The paired parent bootstrap interval for Large minus Small spans {100*d['large_minus_small_ci95'][0]:+.2f} to {100*d['large_minus_small_ci95'][1]:+.2f} percentage points. Small alone transcribed {d['small_only_exact']} entire utterances correctly and Large alone transcribed {d['large_only_exact']}. Training is at its initial stage and the reference transcript chooses the better output stream.")
    challenge=M/'notsofar_challenge_devices/summary.json'
    if challenge.exists():
        d=load(challenge);r.flow.append(PageBreak());r.h('Device-dependent missed turns on the original NOTSOFAR evaluation set')
        r.p('The organizer assigned two physical arrays to each of the 80 CHiME-8 evaluation meetings. All 1,120 channel files and all 80 transcripts were matched to the local release. Four frozen local diarizers used the original frontend and estimated their own speaker counts. NIST independently scored all 640 model/device conditions.')
        r.table(['Model','Turns','Misses on Plaza','Rockfall covers Plaza miss','Plaza covers Rockfall miss','Missed by both'],[[name,x['utterances'],x['plaza_missed'],x['plaza_missed_rockfall_covered'],x['plaza_covered_rockfall_missed'],x['missed_both']] for name,x in d['paired'].items()])
        r.fig('notsofar_original_paired_devices')
        r.p('The same speakers, words and meeting times are observed on both devices. Placement and hardware vary together. The analysis measures mapped speaker activity on each device. It cannot establish lexical recovery or isolate the effect of microphone hardware.')
    device_links=M/'notsofar_device_identity/summary.json'
    if device_links.is_file():
        d=load(device_links)
        r.flow.append(PageBreak());r.h('Cross-device recovery with a fixed speaker identity')
        r.p('Rockfall output streams are linked to Plaza streams using positive temporal overlap between their predictions across the complete recording. Previously undiscovered Plaza identities cannot enter this linked output. Ground truth determines how each Plaza identity is scored and which turns meet the recovery thresholds.')
        r.table(['Profile','Scoring assignment','Initial misses','Recovered','Previously covered','Lost'],[[v['profile'],v['identity'],v['missed'],v['recovered'],v['covered'],v['damaged']] for v in d['all_conditions']])
        r.fig('notsofar_cross_device_identity')
        r.p('The source table also splits turns by overlap, first appearance and total speaker activity below ten seconds. Yamaguchi (arXiv:2611.19160v1, November 2026) studied lost speakers and selective short-window reruns of an eight-slot model. Here the intervention changes the physical recording device for the same words and meeting, and measures the consequences of linking output identities. This exploratory comparison uses no held-out confirmation cohort.')
    for cohort in ('dev/scores','test/scores_first_pair','test/scores'):
        base=M/'notsofar_native_whisper'/cohort
        if not (base/'summary.json').exists():continue
        d=load(base/'summary.json')
        r.flow.append(PageBreak());r.h('Original organizer speech recognition on unseparated device audio')
        r.p(f"The organizer's Whisper Large-v3 configuration and native word timing were applied to {d['devices']} unseparated microphone inputs from {d['meetings']} meetings ({cohort}). The original large-v3 weight has a published SHA256. The released organizer dependency list specifies a Git URL without a commit. This run uses the September 2024 release, English transcription, beam size five and a two-second hallucination-silence threshold.")
        r.table(['Speaker assignment','Word errors','Reference words','Organizer tcpWER'],[[v['profile'],v['errors'],v['words'],f"{100*v['rate']:.2f}%"] for v in d['conditions'] if v['metric']=='organizer tcpWER'])
        if d['kaldi_matched_devices']:
            import csv
            with (base/'same_waveform_backends.csv').open() as f:paired=list(csv.DictReader(f))
            matrix=[]
            for name in sorted({v['profile'] for v in paired}):
                group=[v for v in paired if v['profile']==name]
                matrix.append([name,len(group),sum(int(v['reference_words']) for v in group),sum(int(v['kaldi_errors']) for v in group),sum(int(v['native_whisper_errors']) for v in group)])
            r.table(['Same input and reference','Devices','Words','Kaldi errors','Whisper errors'],matrix)
        r.p('The common-backend comparison varies the recognizer and its decoding/segmentation together. Reference-activity assignment requires ground truth. Local EEND scores depend on the locally trained diarizers. The organizer separation pipeline and the paper-trained MCA separator have distinct inputs.')
    for cohort in ('dev/scores','test/scores_first_pair','test/scores'):
        p=M/'notsofar_challenge_sc_nsd'/cohort/'summary.json'
        if not p.is_file():continue
        d=load(p);r.flow.append(PageBreak());r.h('Spectral initialization and NSD on the organizer microphone')
        r.p(f"The cited spectral clustering initializer generated speaker identities on {d['devices']} recordings from {d['meetings']} NOTSOFAR meetings ({cohort}). The available pretrained NSD branch was run on native 10 ms features and the same physical channel. Each condition assigned the same native Whisper words to predicted speaker streams. Separate NIST scoring includes overlap with zero collar.")
        r.table(['Activity model','DER','Mean JER','Count MAE','Organizer tcpWER','Timed tcpWER','Stage RTF'],[[v['profile'],f"{100*v['DER']:.2f}%",f"{100*v['mean_device_JER']:.2f}%",f"{v['mean_device_count_AE']:.2f}",f"{100*v['organizer_tcpWER']:.2f}%",f"{100*v['timed_tcpWER']:.2f}%",f"{v['combined_stage_RTF']:.3f}"] for v in d['profiles']])
        r.p('Both hypotheses use fully estimated enrollment. The standalone DCF branch has unverified independent RTM training history. Seven-channel posterior fusion, adapted separation and the original trained multichannel network are distinct experiments. For paired arrays, meeting-level resampling keeps both views of the same conversation together.')
    for cohort in ('dev/scores','test/scores_first_pair','test/scores'):
        p=M/'notsofar_challenge_nsd_spatial'/cohort/'summary.json'
        if p.is_file():
            v=load(p);r.h('Seven-channel refinement on the same estimated speakers')
            r.p(f"The {cohort} cohort contains {v['devices']} assigned arrays from {v['meetings']} meetings. Applying native WPE and cACGMM to the qualified NSD activity gave DER {100*v['DER']:.2f}% and organizer tcpWER {100*v['organizer_tcpWER']:.2f}% ({v['word_errors']:,} errors over {v['reference_words']:,} words). The unchanged native reference-channel transcript is assigned to the resulting speaker activity. Recorded stage RTF was {v['stage_RTF']:.3f}, including source interleaving verification. The paired arrays share speech and references.")
    count=M/'mmau_speaker_count/summary.json'
    if count.is_file():
        v=load(count);r.flow.append(PageBreak());r.h('Speaker-count questions on actual MMAU speech clips')
        r.p('The publisher annotates 29 MELD questions in the Counting subcategory of MMAU test-mini. Qwen2-Audio received the question and its choices. The four frozen EEND models predict a first-stop count from the identical mono samples. The primary analysis uses clips that fit the complete 30-second frontend. The source ledger also records longer clips and nonnumeric DIRECT answers.')
        r.table(['Full-clip input','Clips','Distinct audio','Exact','Undercount','Overcount','Numeric MAE'],[[x['model'],x['n'],x['unique_audio'],x['correct'],x['undercount'],x['overcount'],f"{x['conditional_numeric_MAE']:.2f}"] for x in v['groups'] if x['cohort']=='whole clip'])
        r.fig('mmau_matched_speaker_counts')
        r.p('The counting labels come from the official multiple-choice benchmark. Source and episode relationships beyond identical audio hashes are unknown. Speaker identities, reference activity and timed overlap are unavailable for these questions. The RAISE semantic router was outside this comparison.')
    for name,figure in [('libricss','libricss_spatialnet_runtime_regimes'),('notsofar','notsofar_kaldi_runtime_regimes')]:
        run=M/('recovered_runtime_'+name)/'summary.json'
        if not run.is_file():continue
        v=load(run);r.flow.append(PageBreak());r.h('Native processing time across host conditions — '+name)
        r.table(['Host regime','Groups','Input hours','Stage hours','Pooled RTF','Median latency (s)','95th percentile (s)'],[[z['regime'],z['groups'],f"{z['input_s']/3600:.2f}",f"{z['stage_s']/3600:.2f}",f"{z['pooled_RTF']:.3f}",f"{z['median_group_latency_s']:.1f}",f"{z['p95_group_latency_s']:.1f}"] for z in v['conditions']])
        r.fig(figure)
    event=Path('results/logs/host_incident_20261122/boot_audit.json')
    if event.exists():
        h=load(event); q=h['receipts_at_audit']
        r.flow.append(PageBreak());r.h('Execution interruption and recovery evidence')
        r.p('The Linux EFI crash dump recorded a system-wide out-of-memory kernel panic on 22 November 2026. The host rebooted at 05:15 KST. At 05:10 the host had 5.72 GiB available and 99.98% of swap was used. Persistent checkpoints and hypotheses survived. The RAM-backed copy of 132,553 source FLACs disappeared.')
        integrity=Path('results/logs/host_incident_20261122/group_integrity.json')
        verified=load(integrity)['notsofar_timed_asr/test']['verified'] if integrity.exists() else None
        r.table(['On disk after restart','Count'],[['PATSE physical-steering recordings',q['patse_geometry']],['SpatialNet test utterances',q['spatialnet_utterances']],['NOTSOFAR meeting receipt paths',q['timed_meetings']],['NOTSOFAR receipts with verified CTM and protocol',verified if verified is not None else 'Pending']])
        r.p('The replacement executor admits one workload at a time, caps the entire group at 24 GiB of memory and 512 MiB of swap, and checks host reserves during execution. Completed stages have native receipts. Logs from interrupted stages are historical. The complete Linux evidence and execution controls are in docs/host_recovery.md.')
        room=event.parent/'patse_replayed_room.json'
        if room.is_file():
            v=load(room)
            r.p(f"On resumed PATSE room 71 the session, all {v['identical_scene_fields']['windows']} windows, noise and RIR hashes, SNR and gain match the pre-restart trace. Mean training loss per window differed by {v['mean_window_loss_delta']:+.6f}. The earlier unsaved weights for that room are unavailable. The restored 70-room parent and resulting 71-room checkpoint are separately identified.")


def observation_cards(add):
    d=load(M/'libricss_joint_failure/summary.json');e=load(M/'libricss_joint_failure/estimated_alignment_summary.json')
    add('Observation 20 — Speaker identity matching changes the estimated gain from action choice',
        'Can a second action recover additional utterances given only existing identities?',
        'Five actions on 54 original LibriCSS recordings. Recovery requires at least 50% activity coverage after less than 5% initial coverage.',
        f"Of {e['missed']} initially missed utterances, independent reference matching gives {d['union']} covered by the union and {d['best_fixed_count']} by the best fixed action. Mapping new outputs to existing predicted identities gives {e['union']} for both.",
        'libricss_joint_activity_heatmap and libricss_estimated_alignment.csv.',
        'Part of the measured action complementarity depends on access to the reference identity assignment.',
        'A method restricted to the initial speaker inventory cannot introduce a completely absent speaker identity.',
        'Evaluate identity discovery and remapping separately from selecting a separator. Treat their failure rates as distinct design constraints.',
        'Five actions, nine parent sessions and shared source recordings. Activity coverage does not determine lexical correctness. Test-time matching using complete recordings also uses future speech.')
    if (M/'replay_processing_budget/summary.json').is_file():
        import pandas as pd
        x=load(M/'replay_processing_budget/summary.json')
        scores=pd.read_csv(M/'replay_processing_budget/policies.csv')
        quarter=scores[(scores.fraction==.25)&(scores.seed_index==-1)].set_index('method')
        add('Observation 21 — Full reprocessing raises word errors despite recoverable recordings',
            'Can a fixed partial target extractor help individual recordings while worsening the complete corpus?',
            'All 260 original four-channel recordings in 65 calibration-speaker-disjoint dialogues. A common Silero/Whisper first pass, 28-update PATSE and reference-assigned cpWER.',
            f"Processing all targets reduces edit counts on {x['improved']} recordings, increases them on {x['harmed']}, and adds {-x['full_saved_edits']:,} edits overall. At 25% of incremental stage time the raw, word-density and reference-oracle policies have cpWER {100*quarter.loc['Raw channel','cpWER']:.2f}%, {100*quarter.loc['Transcript density','cpWER']:.2f}% and {100*quarter.loc['Reference oracle','cpWER']:.2f}%.",
            'replay_budget_word_errors and results/metrics/replay_processing_budget/recordings.csv.',
            'Some recordings contain recoverable material; indiscriminate processing consumes compute and can increase errors.',
            'The fixed extractor provides no decision about when to retain the input. The simple density rule captures only a fraction of the conditional headroom.',
            'Compare any proposed scheduler with bypass and identical-cost fixed processing. Evaluate whether its inference-time signal forecasts both gains and damage.',
            'Partial training, supplied directions, repeated placements and offline warm stage timings. The oracle sees references and actual action costs. Complexity, hardware contention and omitted acquisition costs limit deployment conclusions.')
    q=M/'replay_phrase_attribution/summary.json'
    if q.is_file():
        d=load(q);vals={(v['raw_present'],v['category']):v for v in d['conditions'] if v['n']==d['primary_words']}
        correct=vals[True,'intended_only'];both=vals[True,'intended_and_other'];wrong=vals[True,'other_only']
        add('Observation 22 — A correct phrase can appear on several extracted streams',
            'When recognizable words survive separation, do they stay exclusive to the requested target?',
            'Original four-word phrases appearing once across a dialogue were anchored to independently verified utterances. Native ASR segments had to overlap the source interval by at least 150 ms.',
            f"Of {correct['total']:,} phrase placements recognized on raw audio, {correct['count']} appeared only on the intended output, {both['count']:,} on the intended and other outputs, and {wrong['count']} exclusively on another output. The estimated duplicated-on-intended-and-other fraction is {100*both['fraction']:.1f}% with a dialogue-bootstrap interval of {100*both['low']:.1f}–{100*both['high']:.1f}%.",
            'replay_wrong_stream_phrases and results/metrics/replay_phrase_attribution/phrases.jsonl.gz.',
            'Recognizing the right words on one stream can coexist with substantial cross-stream duplication.',
            'Any lexical recovery criterion that only asks whether one output contains a phrase will count some duplicated output as successful.',
            'Test a verification rule that checks whether a recovered phrase is exclusive to the intended speaker and retain bypass when attribution is uncertain.',
            'The n-grams overlap. Only acoustically verified source intervals contribute. Acoustic cross-talk and incidental recognizer text have not been independently separated; acoustic hallucination is unadjudicated.')
    q=M/'beyond_der_local/analysis_eda/summary.json'
    if q.is_file():
        x=load(q);z={r['dataset']:r for r in x['comparisons']}
        add('Observation 23 — The effect of changing the attractor reverses across corpora',
            'Does an EDA attractor consistently improve on the TA attractor under identical local training?',
            'Both decoupled-objective models trained for 150 epochs. Selection used ten development-ranked weights and froze both models before deployment on LibriCSS and NOTSOFAR.',
            f"EDA minus TA DER was {100*z['libricss']['paired_DER_difference']['value'][0]:+.2f} points on 54 LibriCSS recordings and {100*z['notsofar']['paired_DER_difference']['value'][0]:+.2f} points on 129 NOTSOFAR meetings. EDA covered {z['notsofar']['newly_covered']:,} previously missed NOTSOFAR utterances and lost {z['notsofar']['lost_coverage']} previously covered ones.",
            'beyond_der_attractor_count and results/metrics/beyond_der_local/analysis_eda/summary.json.',
            'Changing the attractor changed both the sign of the aggregate effect and which reference turns retained activity.',
            'A single average gain obscures failure on LibriCSS. Model architecture cannot compensate uniformly for training and recording-domain differences.',
            'Evaluate future discovery and recovery policies across microphone, roster and activity distributions with independent identity scoring.',
            'Models use local training. Independent reference-based session assignments define activity recovery. Neither source-domain causality nor lexical recovery follows from these comparisons.')
    mechanism=M/'spatialnet_selective_asr/damage_mechanism.json'
    if mechanism.exists():
        d=load(mechanism);v=load(M/'spatialnet_selective_asr/summary.json')
        add('Observation 24 — A higher recognizer margin can select an empty transcript',
            'Can the original sentence confidence choose a useful stream without the reference transcript?',
            'A lower-quartile rule on 544 development utterances triggered real two-pass processing. Fifty-four independent test source utterances contributed one waveform per recording. The 100-update SpatialNet and original Kaldi decoder supplied both streams.',
            f"Of {d['triggered']} switched outputs, {d['worse']} increased word errors and {d['improved']} reduced them. Two selected streams returned no words. Overall errors changed from {v['raw_errors']} to {v['errors']} over {v['words']:,} words. A reference oracle over the very same attempted outputs would produce {v['attempted_oracle_errors']} errors.",
            'spatialnet_live_confidence_damage and results/metrics/spatialnet_selective_asr/scored_utterances.jsonl.',
            'Kaldi measures competition among sentence paths inside one lattice. A stream containing only one surviving path can have an extremely high margin even when its transcript is empty.',
            'Sorting outputs by that margin alone permits a low-information path to replace an audible utterance. Thirteen interventions incurred additional compute for one edit-count improvement.',
            'Test independent speech-preservation or cross-stream attribution checks before using a confidence increase to replace a raw transcript.',
            'The cohort uses supplied utterance boundaries, local partial weights and a shared machine. Two empty outputs establish an observed failure case. They do not explain all twelve deteriorations.')
    cfile=M/'mca_long_context/summary.json'
    if cfile.exists():
        v=load(cfile);a,b,c=v['comparisons']
        add('Observation 25 — Mask and covariance windows have different effects',
            'Does increasing temporal context benefit both stages of the same beamformer?',
            'Three-second and 12.8-second inputs shared identical central STFT frames, seven microphones, physical reference and target time samples. Six independent original NOTSOFAR scenes supplied 33 active target instances.',
            f"Changing only mask-estimation context gave {a['delta_dB']:+.2f} dB (scene-bootstrap 95% interval {a['low']:+.2f} to {a['high']:+.2f}). Changing only covariance duration with reference masks gave {c['delta_dB']:+.2f} dB ({c['low']:+.2f} to {c['high']:+.2f}). The learned-mask covariance effect was {b['delta_dB']:+.2f} dB ({b['low']:+.2f} to {b['high']:+.2f}).",
            'mca_mask_and_covariance_context and results/metrics/mca_long_context/source_actions.jsonl.',
            'The shared central waveform removes changes in the scored speech segment as an explanation for this comparison. Extra mask context and extra covariance samples affected different operations.',
            'One fixed time window for all operations offers no independent control over mask context and covariance stationarity.',
            'Compare adaptive covariance duration against a fixed short reference while holding the mask-estimation context and evaluation samples fixed.',
            'Six scenes, reference speaker activity and a six-update separator trained on three-second windows. The data do not identify a unique physical mechanism or the optimum window in a fully trained model.')
    author=M/'spatialnet_author_demos/attribution.json'
    if author.exists():
        v=load(author.parent/'summary.json')
        rows={r['action']:r for r in v['scopes'] if r['scope']=='author_anchor' and r['split']=='test'}
        at={r['model']:r for r in load(author)['results'] if r['split']=='test'}
        s=at['small']
        add('Observation 26 — Trained output streams can be intelligible yet assigned to the wrong target',
            'Which choice matters more on these original samples: separator size or target-stream assignment?',
            'All ten author-published seven-channel LibriCSS mixtures were matched to original physical waveforms. Nine test anchors contain 295 target words. The same original decoder processed both outputs of each trained separator. One development example and one independently verified secondary utterance are separate.',
            f"The raw input had {rows['author_raw']['errors']} edits. Reference-guided output choice gave {rows['small_oracle']['errors']} edits for Small and {rows['large_oracle']['errors']} for Large. Selecting the higher sentence margin instead gave {rows['small_margin']['errors']} and {rows['large_margin']['errors']} edits. Each model switched outputs on {s['changed_streams']}/9 anchors, and {s['switched_with_extra_errors_and_other_exclusive']} of those switches contained a phrase unique to an overlapping speaker’s transcript. An oracle allowed to choose between both sizes and bypass achieved {v['complementarity']['either_oracle_bypass_errors']} edits.",
            'spatialnet_published_stream_recognition, spatialnet_author_demos/scored.jsonl and spatialnet_author_demos/phrase_support.jsonl.',
            'Both trained models produced an output with good target words on these examples. In several cases the margin selected a stream with text supported by the competing speaker. Sentence confidence describes the recognition of that stream and provides no direct target identity.',
            'Even with high-quality separation, selecting a stream from sentence confidence alone discarded much of the available target recognition. The additional oracle gain from changing separator size was one edit once target identity was supplied.',
            'Evaluate target-speaker verification and a safe fallback independently of action scheduling. Measure their relative contributions while retaining both decoded streams.',
            'All examples were selected by the authors at 40% nominal overlap. No inference checkpoint or per-model compute was available. Four-word support lacks independent word times on partly overlapping turns. The comparison supplies anchor boundaries and does not establish a population effect.')

    ab=M/'spatialnet_representation_ablation/figure.json'
    if ab.exists():
        v=load(ab.parent/'summary.json');fit={r['representation']:r for r in v['probes'] if r['readout']=='refit'}
        ac={r['action']:r for r in v['acoustic']}
        ild=fit['remove_ILD'];dg=ac['remove_ILD']
        add('Observation 27 — Level cues affect two objectives differently in an intermediate SpatialNet',
            'Does suppressing inter-channel level difference change count accuracy and source reconstruction in the same direction?',
            'At 1,000 local updates, preserve all physical microphone phases and replace the seven channel magnitudes with the reference magnitude. Train count probes on three scenes and score nine other scenes. Use the capacity-matched source subset for SI-SDR.',
            f"Count accuracy fell from {100*fit['full']['accuracy']:.2f}% to {100*ild['accuracy']:.2f}% on {ild['n']:,} frames. The paired change had a 95% scene-bootstrap interval of {100*ild['paired_scene_CI95'][0]:.2f} to {100*ild['paired_scene_CI95'][1]:.2f} pp. Across {dg['targets']} sources in {dg['scenes']} scenes, the mean acoustic change was {dg['delta_vs_intact']:+.2f} dB ({dg['paired_scene_CI95'][0]:+.2f} to {dg['paired_scene_CI95'][1]:+.2f}).",
            'spatialnet_frozen_cue_ablation, frame_predictions.csv and source_scores.csv in results/metrics/spatialnet_representation_ablation.',
            'A cue carrying information for counting also shifted the separation output unfavorably on these capacity-matched source images.',
            'A single acoustic gain score cannot describe how much speaker-count information the representation retains.',
            'Measure speaker-presence errors and waveform recovery jointly when evaluating feature or channel selection.',
            'Nine validation scenes for counting and four for the acoustic contrast. Removing cues after training changes the input distribution. The checkpoint is intermediate, the separator has two outputs and the probe is linear.')
    steering=M/'replay_steering_choice/all/summary.json'
    if steering.exists():
        v=load(steering);e={r['method']:r for r in v['full_budget']};lex=v['lexical']
        add('Observation 28 — The oracle gains more from bypass than from switching steering methods',
            'At the full recorded budget, how many additional word edits can be avoided by adding the second steering method after allowing bypass?',
            'Hold constant the 28-update PATSE checkpoint, four microphones, 65 source dialogues, 260 acoustic recordings and Whisper Large-v3. Score the raw, empirical and physically steered outputs on 63,976 reference words across placements.',
            f"Empirical processing on every recording gave {100*v['empirical_cpWER']:.2f}% cpWER, geometric processing {100*v['geometry_cpWER']:.2f}% and raw {100*v['raw_cpWER']:.2f}%. Empirical steering with oracle bypass avoided {e['Oracle empirical']['saved_errors']} edits relative to raw. Adding physical steering to these choices avoided a further {e['Oracle both']['saved_errors']-e['Oracle empirical']['saved_errors']} edits. Among {lex['initially_inexact']} initially inexact placements with clear boundaries, {lex['both']} were recovered by both and none exclusively by either.",
            'replay_steering_budget_all and results/metrics/replay_steering_choice/all/recordings.csv.',
            'The benefit of retaining the raw transcript exceeded the marginal value of the additional steering action. Exact recovery on the unambiguous subset showed little complementarity between these two steering rules.',
            'Uniformly processing every meeting produced additional word errors on this checkpoint. A chooser between two processed outputs alone cannot retain an already-correct raw result.',
            'Include unchanged input as an explicit action. Evaluate confidence-guided bypass before introducing a more expensive steering selector.',
            'Extraction uses known target directions and an intermediate model. Source placements repeat the same dialogue. The lexical subset excludes ambiguous boundaries. Measured runtimes span two host-load regimes, and oracle choices use references.')
    if (M/'speaker_channel_budget/summary.json').is_file():
        v=load(M/'speaker_channel_budget/summary.json')
        p={row['level']:row for row in load(M/'speaker_channel_choice/summary.json')['profiles']}
        add('Observation 29 — Finer channel selection preserved existing activity without increasing recovery',
            'Do different speakers need different microphone subsets to recover a missed turn?',
            'Use the same fixed speaker assignment on 4,479 test turns from 54 LibriCSS recordings. Purchase complete two-, four- or seven-channel actions at their measured wall times. Compare the 11 registered budgets.',
            f"The maximum additional recall count from speaker-level choice over recording-level choice was {v['maximum_additional_speaker_over_recording']} at any budget. Each recovered {v['full_budget']['dynamic']} of the {v['initial_misses']} misses at the largest budget. Without a budget constraint the development-fixed policy damaged {p['development_fixed']['damages']} previously covered turns and speaker-wise hindsight damaged {p['recording_speaker_oracle']['damages']}. Earlier verified turns recovered {p['earlier_verified_turns']['recoveries']} and damaged {p['earlier_verified_turns']['damages']}.",
            'libricss_shared_subset_budget, libricss_speaker_channel_choice and speaker_channel_budget/purchase_ledger.jsonl.',
            'On these inputs, finer-grained reference knowledge changed which correct turns survived. The additional flexibility yielded no extra recovered turns over a recording-level oracle.',
            'The fixed seven-channel action damages a small number of previously covered turns. Even using privileged earlier outcomes of the same speaker failed to reproduce the hindsight result.',
            'Measure preservation as a distinct design objective before investing in per-speaker scheduling for extra recall.',
            'Three nested subsets and one spatial refinement, nine parent sessions and supplied identity/coverage. A new separation action or a different geometry could change the result. Benefits at word level require independent evaluation.')
    if (M/'notsofar_matched_extractors/summary.json').is_file():
        v=load(M/'notsofar_matched_extractors/summary.json')
        metrics=next(row for row in v['results'] if row['scope']=='all' and row['threshold_dB']==1.)
        add('Observation 30 — The better array subset depended on the target source image',
            'Does a full microphone array dominate on the same acoustic target?',
            'Run the official ArrayDPS prior for 400 steps on five released simulator crops from three validation scenes. Compare four and seven physical microphones using the same reference microphone, sample clock, 8 kHz bandwidth and known source count.',
            f"More than 1 dB of SI-SDR improvement occurred on {metrics['success']['array_four']}/13 targets for four microphones and {metrics['success']['array_seven']}/13 for seven. The four-microphone action was the only successful action on {metrics['unique']['array_four']} targets and seven microphones were uniquely successful on {metrics['unique']['array_seven']}. Their union reached {metrics['any']}/13.",
            'notsofar_matched_extractor_sources and notsofar_matched_extractors/sources.jsonl.',
            'A fixed full-array action left improvements available on a smaller physical subset. Which action succeeded depended on the target and mixture for this comparison.',
            'One sample of the blind separator with a known source count could not deliver the better output for every target.',
            'Treat target-specific acoustic verification as a hypothesis to test across independent scenes and repeated sampler seeds.',
            'Only three validation scenes, one sampler trial per input, retrospective one-to-one source assignment and an acoustic threshold. Microphone count, subset geometry and stochastic variability are confounded. This pilot gives no estimate of additional words recovered in a meeting.')
    if (M/'notsofar_device_identity/summary.json').is_file():
        results=load(M/'notsofar_device_identity/summary.json')
        sample=[v for v in results['all_conditions'] if v['profile']=='hybrid_alpha2']
        x={r['identity']:r for r in sample}
        add('Observation 31 — Switching microphones recovered some missed activity and damaged previously covered turns',
            'When the same conversation is recorded twice, how many existing speaker identities retain useful coverage on the other device?',
            'Compare the two assigned seven-channel arrays for each of the 80 original NOTSOFAR meetings. Four local EEND models use the same thresholds and seven-channel mean frontend. Link output speakers by predicted activity overlap over the complete meeting. A miss has less than 5% mapped coverage and a recovery reaches 50%.',
            f"For the hybrid TA with α=2, {x['predicted']['missed']:,} of {results['turns_per_profile']:,} Plaza reference turns were missed. The Rockfall recording covered {x['independent']['recovered']} of these under separate reference rematching and {x['predicted']['recovered']} with predicted links. With predicted links, switching every turn dropped {x['predicted']['damaged']:,} of {x['predicted']['covered']:,} previously covered turns below 50%.",
            'notsofar_cross_device_identity and notsofar_device_identity/conditions.csv.',
            'The physical recording changes activity coverage on the same speech. An aggregate DER comparison omits the opposite transitions of individual turns.',
            'Changing the input device for every speaker also changes coverage of speakers that the initial device captured. Recovering a missing identity requires additional evidence if the initial output roster lacks that speaker.',
            'Test selection and identity verification jointly using original multichannel audio. Quantify preserved turns and words alongside gains on the missing ones.',
            'Hardware and placement change together. Predicted identity linking uses future audio. The measurements concern locally trained diarizers and activity coverage. The effect on lexical accuracy and online selection needs separate testing.')
    for cohort in ['test/scores','test/scores_first_pair','dev/scores']:
        folder=Path('results/recovery_oracle/notsofar_native_actions')/cohort
        if not (folder/'figure.json').is_file():continue
        v=load(folder/'summary.json')
        a=next(r for r in v['actions'] if r['action']==v['dev_fixed'])
        add('Observation 32 — Activity recovery and reference-word recovery on matched devices',
            'Do channel selection, spatial clustering and native adaptation recover the same turns and their reference words?',
            f"Compare 13 microphone subsets, WPE/cACGMM and five-epoch KD with the same channel-zero identity assignment and Whisper output, over {v['unique_reference_turns']} distinct turns in {v['meetings']} meeting(s), {cohort}. A miss has under 5% activity coverage, a recovery reaches 50%.",
            f"The development-selected action recovered {a['recovered']} of {v['initially_missed']} missed turn/device instances and damaged {a['damaged']} of {v['initially_covered']} initially covered instances. A per-turn oracle reached {v['any_action']}. In {v['any_with_all_ref_words_gained']} initially missed instances, an action both recovered activity and newly covered all normalized reference words. Only the channel family succeeded on {v['families']['channels']['unique']}, spatial clustering alone on {v['families']['spatial']['unique']}, and adaptation alone on {v['families']['adapted']['unique']}.",
            load(folder/'figure.json')['figure']+' with initial_misses.csv.gz and device-level turn_actions.csv.gz.',
            'The fixed identity map exposes transitions hidden by independent per-action speaker permutations. Recovery of activity places a smaller requirement on the system than full reference-word coverage.',
            'A channel or activity intervention can change who receives a recognized word, but it cannot add lexical content missing from a frozen recognizer output.',
            'Measure both activity and word recovery before choosing between an attribution repair and a new recognition pass. The per-turn action union bounds additional activity gains for these specific measured interventions.',
            'Whole-recording transductive processing, a local teacher and an exploratory cohort. Duplicate device captures share reference speech. A fully covered reference turn can still have extra inserted words; their times are saved separately. Noise and separation effects on a second recognition pass require independent measurements.')
        break
    source=M/'mca_joint_original_crops/source_evaluation.json'
    if source.is_file():
        measured=load(source)
        gain,oracle=measured['comparisons']
        means=measured['phase_means']
        add('Observation 33 — Joint training restored separation quality to the microphone level on the held-out crops',
            'Does improving the printed joint training objective produce a better waveform than the reference microphone?',
            f"Train the NSD and MC modules together for 20 epochs on 12 aligned windows from six original simulation scenes. Score {measured['targets']} active source images from {measured['windows']} windows in {measured['scenes']} other scenes with the same seven microphones, native source slot and MVDR.",
            f"Relative to the raw microphone, mean SI-SDR changed from {means['initial']:+.3f} dB at initialization to {means['trained']:+.3f} dB. The paired improvement was {gain['mean']:+.2f} dB (95% scene-bootstrap interval {gain['ci_low']:+.2f} to {gain['ci_high']:+.2f}). Replacing learned activity with reference activity on the trained separator changed mean SI-SDR by {oracle['mean']:.2g} dB.",
            'mca_joint_training_heldout_sources and results/tables/mca_joint_training_heldout_sources.csv.',
            'The improvement over initialization eliminated most of the loss caused by the untrained separation path. The average waveform quality after training was close to the original microphone.',
            'Development mask loss and an improvement against initialization alone would miss the absence of a mean gain over the input. Supplying perfect activity produced almost identical outputs for this checkpoint.',
            'Retain raw audio as a candidate action, measure improvement against it per source, and test whether the separator actually changes its output when activity changes.',
            'Six independent validation scenes, oracle source enrollment and 240 optimizer updates. Correlated target slots share mixture windows. These data provide neither an asymptotic training result nor a conclusion about the authors’ unavailable model.')
    p=Path('results/failure_analysis/notsofar_wearer_reference/test/scores_first_pair/summary.json')
    if p.is_file():
        q=load(p);groups=[g for g in q['groups'] if g['input']=='enhanced']
        def totals(extra,field):return sum(g[field] for g in groups if g['insertion']==extra)
        add('Observation 34 — Extra words often matched another physical wearer more closely',
            'Do fixed-identity extra words show different physical speaker association in the same decoded stream?',
            'Analyze an original held-out meeting on two seven-channel arrays. Collect the four independent wearable microphones after scoring and match identities from the publisher transcription. Compare peak absolute normalized waveform correlation at word time with the assigned and all other wearers.',
            f"On {q['eligible']:,} of {q['records']:,} word/device instances, the assigned wearer had the largest correlation for {totals(True,'own_above_all_other'):,}/{totals(True,'tokens'):,} inserted words and {totals(False,'own_above_all_other'):,}/{totals(False,'tokens'):,} other decoded words. Each device shows the direction of this association separately in the source table.",
            q['figure']+' and notsofar_wearer_reference/test/scores_first_pair/words.csv.gz.',
            'Many extra tokens occurred in acoustic intervals with a stronger match to another physical microphone. A transcript insertion on a fixed speaker stream can coexist with real speech elsewhere in the meeting.',
            'A recognizer confidence or output-to-output similarity cannot directly tell which person wore the microphone carrying the strongest acoustic match.',
            'Test whether microphone-array measurements available at inference can approximate this offline speaker-attribution evidence while preserving correct words.',
            'One independent meeting with repeated physical captures. The reference identity is assigned offline, wearable microphones also pick up other voices, and other decoded words include substitutions. Association does not adjudicate acoustic hallucination. An independent meeting-level confidence interval cannot be estimated.')

    p=Path('results/failure_analysis/beyond_der_ami_concurrency/summary.json')
    if p.is_file():
        d=load(p)
        a=next(x for x in d['conditions'] if (x['channel'],x['profile'],x['scope'])==('Array1-01','baseline','all'))
        b=next(x for x in d['conditions'] if (x['channel'],x['profile'],x['scope'])==('Array1-01','baseline','exact roster'))
        lo,hi=a['solo_fraction_CI95']
        add('Observation 35 — Most distant-microphone false-alarm speaker time occurred during solo speech',
            'Can a correct total meeting speaker count coexist with excessive simultaneous activity?',
            f"Split all {d['model_recordings']} overlap-inclusive scored outputs from {d['meetings']} AMI meetings at native annotation and hypothesis boundaries. Reconcile the durations with the independent NIST-checked scores. Bootstrap whole meeting series.",
            f"For the baseline TA distant microphone, solo speech accounted for {100*a['solo_fraction_of_FA']:.1f}% of false-alarm speaker time (four-series 95% interval {100*lo:.1f}–{100*hi:.1f}%). In the {b['meetings']} meetings with an exact first-stop count, multiple hypotheses were active during {100*b['solo_reported_overlap_s']/b['true_solo_s']:.1f}% of reference solo time.",
            'ami_false_alarm_by_concurrency and results/failure_analysis/beyond_der_ami_concurrency/count_pairs.csv.gz.',
            'The model frequently activated extra streams while a single reference speaker was talking. Measuring silence errors alone would miss this contribution.',
            'A single count for an entire meeting provides no constraint on how many output streams stay active at a given moment.',
            'Evaluate a frame-level overlap or cardinality check separately from a global speaker-count estimator, retaining separate false-alarm and miss accounting.',
            'Frozen locally trained models, four meeting series and meeting-specific microphone conditions. An exact total count does not establish identity accuracy. No causal effect of a proposed verification module was tested.')

    p=M/'mcorec_development_diarization/count_and_activity.json'
    if p.is_file():
        d=load(p);c=[v for v in d['contrasts'] if v['profile']=='eda_baseline'];activity,count=c
        add('Observation 36 — Lower development DER coincided with a larger speaker-count error',
            'Do changes in duration-weighted diarization error predict changes in global speaker-count accuracy on mono recordings?',
            'Compare frozen 150-epoch local EDA and TA checkpoints on the same 25 MCoRec development recordings. Score all reference activity, including overlap, with zero collar. Compare each estimated first-stop count with the number of speakers active inside that recording’s scoring region.',
            f"EDA minus baseline TA was {activity['mean']:+.2f} percentage points in pooled DER (paired 95% interval {activity['lower']:+.2f} to {activity['upper']:+.2f}) and {count['mean']:+.2f} speakers in count MAE (interval {count['lower']:+.2f} to {count['upper']:+.2f}). Each component of the underlying DER scores matched the independent NIST scorer.",
            d['figure']+' and results/metrics/mcorec_development_diarization/paired_model_differences.csv.',
            'On this cohort the lower-error diarizer by duration made larger mistakes about how many people spoke.',
            'Selecting a model using pooled DER alone would favor the model with worse speaker-count MAE in this comparison.',
            'Measure both reference-time attribution and session-level counts when choosing a candidate-detection model. Track short speakers separately before drawing a recovery conclusion.',
            'These development recordings contributed to checkpoint selection. Public MCoRec test data do not supply timed references. Local training, frequent overlap, and the architectures’ different attractors limit generalization.')

    fixed=Path('results/recovery_oracle/notsofar_fixed_word_identity/summary.json')
    if fixed.is_file():
        import csv
        d=load(fixed);anchor,strict=d['rules']
        with (fixed.parent/'meeting_word_errors.csv').open() as stream:
            rows=[v for v in csv.DictReader(stream) if (v['action'],v['rule'])==('baseline','anchored')]
        missing=sum(int(v['unassigned']) for v in rows);total=sum(int(v['recognized_words']) for v in rows)
        links=load(fixed.parent/'identity_links.json')
        mapped=sum('unassigned' in v['baseline']['initial_lexical_assignment'] for v in links.values())
        add('Observation 37 — Speaker credit for unassigned words changed the apparent recovery damage',
            'How much of the initially correct speaker-attributed word coverage relies on assigning a person to a stream of words with no predicted speaker activity?',
            'Use identical continuous Kaldi words and timestamps on 129 held-out NOTSOFAR meetings. Preserve the initial local TA assignment for evaluation and link each alternative to its activity by predicted overlap. Compare retaining and withholding speaker credit from the unassigned stream. Reconcile the ordinary baseline word errors for every meeting.',
            f"The initial TA left {missing:,} of {total:,} recognized words without overlapping speaker activity ({100*missing/total:.1f}%). The optimal lexical permutation associated this stream with a true speaker in {mapped} meetings. Excluding this association reduced initially word-covered turns from {anchor['initially_covered']} to {strict['initially_covered']} of {d['utterances']:,}. TA hybrid α=1 gained {anchor['actions'][1]['recovered']} turns under each rule. It lost {anchor['actions'][1]['damaged']} previously covered turns under the original anchor and {strict['actions'][1]['damaged']} under assigned-only credit.",
            d['figure']+' and results/recovery_oracle/notsofar_fixed_word_identity/meeting_word_errors.csv.',
            'A retrospective permutation can give words from the fallback stream a speaker identity. That choice changes the pool of turns available to lose during reprocessing.',
            'An aggregate speaker-attributed error or coverage score alone cannot distinguish a word supported by estimated speaker activity from a word credited through a fallback-stream permutation.',
            'Retain an explicit unassigned state and report identity-supported gains, losses and insertions separately when evaluating selective recovery.',
            'This is a post-hoc diagnostic of four local diarizers, one Kaldi backend and a five-second scoring collar. Whole-session matching is retrospective. The strict count is a separate diagnostic from the organizer metric. A newly appearing reference speaker outside the initial identity set cannot be recovered under this matching rule.')

    native=Path('results/failure_analysis/notsofar_initializer_full/summary.json')
    if native.is_file():
        d=load(native)
        changes={r['component']:r for r in d['changes']}
        total,solo,overlap=d['activity']
        lo,hi=changes['DER']['CI95_pp']
        add('Observation 38 — The neural diarizer reduced missed speech and increased total diarization error',
            'When a neural activity model refines spectral clusters, how much missed speaker time is recovered and what happens to previously correct attributions?',
            f"Compare the spectral-clustering enrollment with its released single-channel DCF NSD refinement on the same input in {d['meetings']} official NOTSOFAR evaluation meetings. Each meeting contributes two distinct microphone arrays. Match NIST component scores for every device, and keep the initial enrollment identity for the paired turn analysis.",
            f"Miss changed by {changes['miss_seconds']['delta_pp']:+.2f} percentage points, false alarm by {changes['false_alarm_seconds']['delta_pp']:+.2f}, confusion by {changes['confusion_seconds']['delta_pp']:+.2f}, and DER by {changes['DER']['delta_pp']:+.2f} (95% meeting-bootstrap interval {lo:+.2f} to {hi:+.2f}). Among paired turn/device instances, recovery crossed the registered coverage threshold for {solo['recovered']:,}/{solo['initially_missed']:,} initial misses without overlap and {overlap['recovered']:,}/{overlap['initially_missed']:,} with overlap. In total, {total['damaged']:,}/{total['previously_covered']:,} previously covered instances lost coverage.",
            d['figure']+' and results/failure_analysis/notsofar_initializer_full/per_utterance.csv.gz.',
            'The reduction in missed speaker time was smaller than the increases in false-alarm and confusion time. Retaining the enrolment identity yielded fewer turn recoveries during overlap despite a much larger pool of initial misses there.',
            'Refining the activity of existing cluster identities leaves no direct mechanism for introducing a speaker omitted by the initialization. More predicted activity can also create false alarms.',
            'Evaluate a candidate-generation stage separately for newly appearing speakers and for refinements to known speakers. Measure the cost in extra speaker time alongside the fraction of previously missed turns recovered.',
            'The two arrays capture the same reference speech. This analysis uses a released single-channel DCF component, a cross-corpus evaluation and thresholds on activity. It does not measure lexical recovery, infer causality from the overlap strata, or evaluate the unavailable authors’ full MCA model.')

    cross=Path('results/recovery_oracle/notsofar_sc_array/summary.json')
    if cross.is_file():
        d=load(cross);best=max(d['actions'],key=lambda a:a['recovered'])
        lo,hi=d['gap_recall_CI95']
        add('Observation 39 — A second physical array provided complementary activity but switching could damage more turns than it recovered',
            'Across two microphones and two diarization stages, does a single fixed action recover all the missed turns that any individual action can recover?',
            f"Use the same first channel of each physical array throughout {d['meetings']} NOTSOFAR meetings. Anchor scoring to the initial Plaza spectral clusters. Associate Rockfall cluster identities with Plaza through whole-recording prediction overlap. Reuse this association after the neural refinement.",
            f"Among {d['missed']:,} initially missed turns, the best fixed action recovered {best['recovered']:,}, while the union covered {d['oracle']:,}. The difference of {d['gap']} turns is {100*d['gap']/d['missed']:.2f} percentage points of recall (paired meeting-bootstrap 95% interval {100*lo:.2f} to {100*hi:.2f}). Switching all turns to the best fixed action lost coverage on {best['damaged']:,} of {d['initially_covered']:,} previously covered turns.",
            d['figure']+' and results/recovery_oracle/notsofar_sc_array/per_utterance.csv.gz.',
            'Each action recovered turns that the other two missed, but the union added relatively little recall beyond the best fixed action. Unconditional switching incurred losses on the original correct turns.',
            'A higher recovery count on preselected misses omits losses elsewhere. Even selecting with evaluation labels leaves most of the initial misses outside the candidate set.',
            'Compare the benefit of candidate discovery with the smaller measured headroom from switching these existing candidates. Include preservation of previously correct activity in policy evaluation.',
            'A single channel on each physical array, fixed initial identity inventory, offline alignment and an activity threshold. Word recovery, online ID association and the cost of acquiring a second array were not evaluated here.')

    support=Path('results/failure_analysis/notsofar_nsd_support/summary.json')
    if support.is_file():
        d=load(support);g={v['reason']:v for v in d['stats'] if v['condition']=='All'}
        absent,empty,partial,rejected,accepted=[g[x]['turn_devices'] for x in ('Unmapped identity','No selected window','Under 50% support','Sufficient support, missed','Recovered')]
        total=next(iter(g.values()))['initially_missed']
        add('Observation 40 — Many missed turns could not meet the recovery criterion with their original enrollment',
            'Did the neural diarizer receive the relevant speaker as a candidate over enough of the missed turn?',
            f"Reconstruct the selected identity supports and positive decisions from the native posterior arrays for {d['turn_devices']:,} turn/device instances in {d['meetings']} NOTSOFAR challenge meetings. Keep the original mapping from clusters to reference identities. Validate the recovered coverage against the preceding per-turn score.",
            f"Of {total:,} initial misses, {absent:,} had no mapped cluster, {empty:,} had a mapped identity with zero selected support, and {partial:,} had positive support below 50%. Together these are {100*(absent+empty+partial)/total:.1f}% of initial misses. Another {rejected:,} had sufficient support yet remained below the coverage threshold. Only {accepted:,} crossed it.",
            d['figure']+' and results/failure_analysis/notsofar_nsd_support/per_utterance.csv.gz.',
            'The frozen enrollment and window selector excluded enough frames to rule out recovery in more than half the cases. Even when the relevant identity was available, many overlapped turns remained missed.',
            'Changing the posterior threshold on the available slots cannot introduce an omitted identity or activate it in a window with zero support. Support alone does not guarantee detection.',
            'Measure candidate recall before the activity network and distinguish proposed changes to discovery, window selection and final activity decisions.',
            'The mapping is fixed retrospectively for scoring. A cluster assigned to another person can contain some of the reference voice. These mutually exclusive diagnostics concern an activity criterion and two correlated device captures of the same speech.')

    obs=M/'phasecoder_rsl_test/original_conditions/summary.json'
    if obs.is_file():
        d=load(obs);c={(v['gain'],v['tag']):v for v in d['matched']}
        raw=c['raw','t4'];scaled=c['common_peak','t4'];card=c['raw','t3'];phone=c['raw','t2']
        add('Observation 41 — Laptop obstruction coincided with a large loss of direction accuracy at matched positions',
            'Which recorded changes in the acoustic environment coincide with a loss of direction accuracy at the same target positions?',
            f"Score the complete source archive’s {d['recordings']} original RSL2019 test recordings with the released PhaseCoder weights and a fixed signed-angle decoder. Use the corpus README to associate each condition with the {raw['matched_positions']} target azimuth–distance pairs. Average equally over matched positions and resample whole positions.",
            f"On original PCM, undisturbed mean Acc@10 was {100*raw['mean_clean']:.2f}% versus {100*raw['mean_condition']:.2f}% with the laptop (difference {raw['delta_pp']:+.2f} points, 95% interval {raw['low_pp']:+.2f} to {raw['high_pp']:+.2f}). The laptop difference with common gain was {scaled['delta_pp']:+.2f} points. For raw input, cardboard changed accuracy by {card['delta_pp']:+.2f} points (interval {card['low_pp']:+.2f} to {card['high_pp']:+.2f}); phone babble changed it by {phone['delta_pp']:+.2f} points.",
            d['figure']+' and results/metrics/phasecoder_rsl_test/original_conditions/recording_counts.csv.',
            'The largest observed change was associated with the laptop recordings and persisted under common gain. The available babble recordings did not show a lower mean angular accuracy under either gain setting.',
            'A direction estimate evaluated only on undisturbed recordings does not quantify reliability when a physical object affects the array observation.',
            'Measure spatial reliability under represented obstruction types before using a direction to select a speaker or a channel. Whether this diagnostic predicts real multi-speaker recovery requires a separate experiment.',
            'Single target, one array design, corpus VAD proxy and local angular-coordinate mapping. The laptop angle varied, its exact pose and attenuation are unknown, and takes are separate recordings. This contrast cannot isolate obstruction geometry, identify the acoustic cause or establish an ASR benefit.')

    policy=M/'phasecoder_rsl_test/confidence/summary.json'
    if policy.is_file():
        d=load(policy);acts={v['policy']:v for v in d['policies']}
        all_=acts['switch all'];conf=acts['greater confidence'];strict=acts['p ≥ 0.95']
        add('Observation 42 — Confidence reduced damage when deciding between two direction estimates',
            'Does the relative confidence of two native outputs help identify which changes to accept?',
            f"Compare raw and common-peak PhaseCoder predictions on {d['frames']:,} active 250 ms frames from {d['recordings']} RSL2019 test recordings. The score for an emitted direction sums its probability mass within 10 circular degrees. A fixed relative-confidence rule accepts the scaled output when its score exceeds the original, treating an abstention as having zero acceptance confidence.",
            f"Always switching corrected {all_['gained']} and damaged {all_['lost']} previously correct direction decisions. Switching on greater confidence corrected {conf['gained']} and damaged {conf['lost']}. Requiring an absolute score of at least 0.95 corrected {strict['gained']} and damaged {strict['lost']}. The source table records every threshold, its denominator and its recording-level bootstrap interval.",
            d['figure']+' and results/metrics/phasecoder_rsl_test/confidence/policies.csv.',
            'Relative confidence preserved many initially correct directions that an unconditional switch would lose. Requiring a very high absolute score also discarded many possible gains.',
            'Absolute confidence in one output alone does not identify whether another existing output already points in the correct direction.',
            'Evaluate paired confidence and the cost of rejecting a candidate when designing verification. Test any analogous speaker-identity or ASR policy directly with independent meeting data.',
            'Exploratory analysis of two already computed outputs at one fixed angle convention. This measures single-target localization, with no reduction in the cost of producing both estimates. It does not validate an ASR or diarization policy.')

    subset=M/'phasecoder_rsl_test/channel_subsets/scores/summary.json'
    if subset.is_file():
        d=load(subset);rows=d['subsets'];tri=[r for r in rows if r['channels']==3];full=next(r for r in rows if r['channels']==4)
        interaction=subset.parents[1]/'gain_interaction/summary.json'
        gain_evidence=''
        if interaction.is_file():
            gain=load(interaction)['rows']
            triplets=[r['common_peak'] for r in gain if len(r['subset'])==3]
            full_scaled=next(r['common_peak'] for r in gain if len(r['subset'])==4)
            gain_evidence=f" Applying the same four-channel peak gain to each triplet raised its accuracy to {100*min(triplets):.2f}–{100*max(triplets):.2f}%. The complete array reached {100*full_scaled:.2f}% with that gain."
        add('Observation 43 — Removing a physical microphone left very little localization recovery headroom on this array',
            'Can a smaller physical channel subset recover direction estimates missed by the complete array?',
            f"Run all six two-microphone pairs, four triplets and the complete four-microphone board on the same {d['frames']:,} original-PCM active frames. Verify the complete-array azimuth, distance, elevation and embedding against saved original outputs for each of {d['recordings']} recordings. Use the released positional encoding for each retained geometry.",
            f"Full-array Acc@10 was {100*full['acc10']:.2f}%, compared with {100*min(r['acc10'] for r in tri):.2f}–{100*max(r['acc10'] for r in tri):.2f}% for triplets. The four-channel head abstained on {full['abstained']:,} frames; the triplets abstained on {min(r['abstained'] for r in tri):,}–{max(r['abstained'] for r in tri):,}. Choosing the best subset per recording matched the full array’s {d['full_correct']:,} correct frames. Choosing the best per frame added {d['frame_oracle']-d['full_correct']} correct frames.",
            d['figure']+' and results/metrics/phasecoder_rsl_test/channel_subsets/scores/decisions.csv.gz.',
            'With this native encoder, original input level and array, practically all correct direction decisions were available with four microphones. Most decisions from smaller arrays were abstentions.'+gain_evidence,
            'Microphone removal changes the observed waveforms, the sequence length and the model’s positional encoding. Fewer channels cannot be assumed to supply a comparable localization signal at reduced cost.',
            'Use a measured oracle gain to decide whether adaptive subsetting merits further work. Measure abstention coverage and the consequence of a missing microphone before choosing an embedding for a downstream speaker-selection policy.',
            'One compact physical board, a single target, registered signed-angle decoder, exploratory transfer, and no lexical recovery. The paper’s microphone-count experiment sampled synthetic geometries. Overlap or another array can change the result; the native singleton geometry was undefined.')

    dev=M/'mca_five_epoch_local_teacher/dev/failure_all'
    if (dev/'condition_effects.json').is_file():
        effects=load(dev/'condition_effects.json')
        total=load(dev/'summary.json')
        comp=load(dev/'error_components.json')['difference_pp']
        import csv
        with (dev/'recording_adaptation.csv').open() as f:
            long_gaps=next(row for row in csv.DictReader(f) if row['condition']=='0.0_sil2.9_3.0')
        add('Observation 44 — A pooled improvement in diarization came from one long-pause recording',
            'Does a fixed amount of recording-specific adaptation improve diarization across LibriCSS development conditions?',
            f"Compare the released single-channel precursor before and after five target-recording training epochs with the locally trained teacher. Use all {total['turns']} turns from six conditions in development session 0. Check each before/after duration with NIST md-eval and retain the pre-adaptation speaker mapping for turn-level recovery.",
            f"Pooled DER fell from {100*total['before_DER']:.2f}% to {100*total['after_DER']:.2f}%. DER increased in {effects['worsened']}/6 recordings, by a median of {effects['median_recording_delta_pp']:.2f} percentage points across all six. Excluding the long-pause recording, pooled DER increased by {float(long_gaps['pooled_delta_without_recording_pp']):.2f} points. Across all conditions miss changed by {comp['miss_s']:+.2f} points, false alarm by {comp['fa_s']:+.2f} and confusion by {comp['confusion_s']:+.2f}. Of {total['initial_misses']} initially missed turns, {total['recovered']} became covered. Of {total['covered_before']} initially covered turns, {total['damaged']} fell below the coverage criterion.",
            effects['figure']+' and results/metrics/mca_five_epoch_local_teacher/dev/failure_all/recording_adaptation.csv.',
            'Adaptation suppressed substantial false alarm in the recording with long pauses. Speech omissions increased overall. The other zero-overlap recording, which had short pauses, also deteriorated.',
            'Pooled DER rewards reductions in false alarm even when more reference speech is missed. It does not reveal whether most recordings or previously covered speakers benefit.',
            'Evaluate false alarm, speech coverage and harm on initially correct turns when testing selective adaptation. The leave-one-recording-out result gives a concrete check for sensitivity to a single condition.',
            'One independent development session with six different recordings. Their speakers, content, baseline errors and pause conditions can covary. These comparisons cannot establish a causal pause effect. The published MCA teacher and independent RTM are unavailable.')

    annotation=M/'ramc_reference_counts/ta/summary.json'
    if annotation.is_file():
        x=load(annotation)
        profiles={(v['profile'],v['reference']):v for v in x['conditions']}
        pub='all annotation tracks';people='identified participants'
        a=profiles['baseline',pub];b=profiles['baseline',people]
        h=profiles['hybrid_alpha2',pub];j=profiles['hybrid_alpha2',people]
        add('Observation 45 — An unattributed event track changed how speaker counting errors were interpreted',
            'Do annotation tracks and identified conversational participants give the same assessment of a fixed speaker counter?',
            f"Audit all {x['conversations']} MagicData-RAMC test dialogues against the OpenSLR archive. Score the same three frozen TA predictions with the author RTTM conversion and with only rows assigned to identified participants. Retain the full-waveform scoring regions and the same thresholds. Check both reference variants against NIST.",
            f"All dialogues contained two identified participants and an additional shared G00000000 track with {x['unattributed_events']:,} event intervals in total. The decoupled baseline’s mean absolute count error changed from {a['count_MAE']:.2f} with three reference tracks to {b['count_MAE']:.2f} with two participants. Hybrid alpha=2 changed from {h['count_MAE']:.2f} to {j['count_MAE']:.2f}. None of the three models returned exactly two speakers on these 43 recordings.",
            x['figure']+' and results/metrics/ramc_reference_counts/ta/scores.csv.',
            'The decoupled baseline overcounted the two participants on every recording. Both hybrid settings sometimes predicted too few, so removing the event track affected their average absolute counting error differently.',
            'A count derived from every distinct RTTM label combines identities and unattributed sound events in this corpus. It can obscure the error of a system asked to count people.',
            'Store the annotation role and distinguish participant counts from reference-track counts when training or evaluating a missed-speaker detector. Report both interpretations where a benchmark includes an unattributed track.',
            'One corpus, one post-hoc reference interpretation and three locally trained TA variants. Some unattributed sounds, including laughter, may come from a participant. The event label supplies no identity and does not establish another person’s presence.')
    missed=Path('results/failure_analysis/beyond_der_missed_speakers')
    if (missed/'summary.json').is_file():
        import csv
        with (missed/'paired_crowded.csv').open() as stream:
            cases=[v for v in csv.DictReader(stream) if v['profile']=='hybrid_alpha2']
        evidence=' '.join(
            f"{v['dataset']} {v['split']} had {v['baseline_missed']} baseline and {v['model_missed']} hybrid misses "
            f"among {v['speaker_recordings']} speaker-recordings. The paired change was "
            f"{100*float(v['miss_rate_delta']):+.1f} percentage points "
            f"(95% parent-group bootstrap {100*float(v['lo95']):+.1f} to {100*float(v['hi95']):+.1f})."
            for v in cases)
        add('Observation 46 — Speaker-level miss rates changed in opposite directions across local cohorts',
            'Which reference speakers cross the 5% correctly attributed speech threshold when the TA training objective changes?',
            'Compare local decoupled TA and the speaker-weighted hybrid alpha=2 on identical recordings with five to eight reference speakers. Use the frozen first-stop decoder and per-recording speaker assignment. Each speaker contributes one outcome per recording.',
            evidence,'results/failure_analysis/beyond_der_missed_speakers/paired_crowded.csv and speakers.csv.',
            'The hybrid checkpoint recovered more speaker identities than it lost on the two test cohorts. On MCoRec development it introduced more misses than it removed.',
            'A lower aggregate miss count cannot establish that initially covered speakers remain covered. A missed speaker can have both silence and wrong-identity errors on different solo intervals.',
            'Evaluate candidate recovery on both missed and previously covered speakers and retain corpus-specific transition counts.',
            'The MCoRec development recordings contributed to checkpoint selection. LibriCSS has nine independent test parent sessions. Local training omits the original prior, alpha=2 has an extra warm-start stage, and crossing 5% is a weak activity criterion with no lexical guarantee.')
