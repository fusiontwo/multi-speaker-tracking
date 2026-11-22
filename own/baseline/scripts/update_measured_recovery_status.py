"""Link measured follow-up artifacts into the requirement register without promoting incomplete models."""
import json
from pathlib import Path
from evaluation.io import digest

M=Path('results/metrics')


def steering_results():
    files=sorted((M/'replay_steering_choice').glob('*/summary.json'))
    return [str(p.relative_to(M)) for p in files]+['patse_replay_geometric/full_streamed/summary.json','patse_replay_geometric/full_streamed/target_angle_summary.json']


def edit(path,change):
    p=Path(path);data=json.loads(p.read_text());change(data);p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def register():
    papers={
        'mca_dcf_ds':('Original 1000h NOTSOFAR release byte ranges, full MC six-update pilot and cited MVDR evaluated on six independent validation crops with fixed source identity.',
                    ['mca_original_simulation/summary.json','mca_original_simulation/beamforming/summary.json','mca_original_simulation/spatial_oracle/summary.json','mca_long_context/summary.json']),

        'patse':('TIGER-Large initialized physical-room supervised pilot, LOCATA, clean LibriReplay control and the speaker-disjoint 65-dialogue empirical-steering benchmark.',
                 ['patse_paired_room_supervision/completion.json','locata_patse_paired_room/summary.json','patse_original_asr/activity_and_WER.json','patse_replay_transfer/summary.json','replay_verified_words/summary.json','replay_array_pose/summary.json','patse_replay_geometric/first_dialogue/acoustic_summary.json','patse_replay_geometric/first_dialogue/lexical_summary.json']),
        'arraydps':('Official diffusion prior, full real LOCATA task2 inference and 5 public SMS-WSJ author examples independently rescored.',
                    ['locata_arraydps/summary.json','arraydps_author_examples/summary.json','native_compute/arraydps_repeatability.json']),
        'beyond_der':('Three local trained objectives; full-session transfer to both AMI microphone conditions when all 96 scorer checks pass.',
                      ['beyond_der_pretraining_native_pilot/completion.json','beyond_der_simulation_audit/frozen_evaluation/summary.json','beyond_der_ami/summary.json','beyond_der_voxconverse/summary.json','beyond_der_ramc/summary.json','beyond_der_local/analysis_eda/summary.json']),
        'phasecoder':('Official JAX results on LOCATA and original RSL2019 test_data examples with acoustically verified microphone order.',
                      ['respeaker_geometry/summary.json','phasecoder_rsl/first_four.json','phasecoder_rsl_test/first_two.json','phasecoder_rsl_test/whole_test_directory.json'])}
    for name,(description,files) in papers.items():
        if name=='patse':files=files+steering_results()
        present=[str(M/q) for q in files if (M/q).is_file()]
        if not present:continue
        def patch(d):
            d['measured_followup']=description
            d['evidence']=list(dict.fromkeys(d.get('evidence',[])+present))
            d['full_paper_reproduction']=False
            if name=='patse':
                d['state']=description
                for condition in ['all','75-100']:
                    compared=M/'replay_steering_choice'/condition/'summary.json'
                    if compared.exists():
                        count=json.loads(compared.read_text())['recordings']
                        d['state']+=f' Matched native geometric and empirical steering, raw control and stage budgets verified on {count} recordings (overlap condition {condition}).'
                        break
                d['remaining']='Full 50h/6h corpus training and benchmark extraction/ASR; author training files, exact microphone ordering and unpublished settings.'
                restored=M/'patse_full_dialogue_recovery/state.json'
                d['live_training_state']=str(restored) if restored.is_file() else 'results/metrics/patse_full_dialogue_pass/state.json'
            elif name=='mca_dcf_ds':
                if 'Original simulation crop validation' not in d['state']:d['state']+='; Original simulation crop validation with oracle-activity MC and cited MVDR.'
                for q in ['mca_reconstructed_teacher_corpus/completion.json','mca_reconstructed_teacher/first_train_scene/completion.json','mca_reconstructed_teacher/completion.json','mca_five_epoch_local_teacher/dev/first.json','mca_five_epoch_local_teacher/test/first.json','mca_five_epoch_local_teacher/test/summary.json','mca_joint_original_crops/summary.json','mca_joint_original_crops/source_evaluation.json','mca_joint_long_context/summary.json','mca_joint_long_context/source_evaluation.json','mca_joint_near_field/features.json','mca_joint_near_field/training.json','mca_joint_near_field/source_evaluation.json']:
                    f=M/q
                    if f.is_file() and str(f) not in d['evidence']:d['evidence'].append(str(f))
                devices=[]
                for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
                    for key,folder,filename in [('SC_NSD','notsofar_challenge_sc_nsd','summary.json'),('SI_SSD','notsofar_challenge_nsd_spatial','summary.json'),
                           ('channel_fusion','notsofar_channel_fusion','summary.json'),('Eq14','notsofar_device_adaptation','synthesis.json'),('KD','notsofar_device_adaptation','KD.json'),('adaptive_NSD_MC_MVDR_Whisper','notsofar_adapted_separation','summary.json')]:
                        p=M/folder/cohort/filename
                        if p.is_file():devices.append(dict(stage=key,cohort=cohort,evidence=str(p)))
                d['original_device_evaluations']=devices
                for phase in ('dev/scores','test/scores_first_pair'):
                    fresh=M/'notsofar_joint_checkpoint'/phase/'summary.json'
                    if fresh.is_file():devices.append(dict(stage='Joint_MC_fresh_Whisper',cohort=phase,evidence=str(fresh)))
                d['evidence']=list(dict.fromkeys(d['evidence']+[r['evidence'] for r in devices]))
                d['remaining']='The original RTM, 1000 h plus near-field training, exact joint MC separator, author-trained teacher and final enhanced-speech benchmark. Actual training with our independently reconstructed teacher is recorded by split and stage.'
            elif name=='phasecoder':
                if 'RSL2019 test_data' not in d['state']:d['state']+='; original RSL2019 test_data located and evaluated with verified array order.'
            elif name=='arraydps':
                d['state']=description
                d['remaining']='Full original WSJ-derived benchmark, exact task-specific multi-channel mixtures and author algorithm differences. LOCATA and five author examples scored with separate metrics.'
        edit(Path('baselines')/name/'status.json',patch)
    integrity=Path('results/logs/spatialnet_complete_source_integrity.json')
    if integrity.exists():
        def spatial(d):
            d.update(state='All 132553 original LibriSpeech FLACs independently SHA-verified; original mixer bit parity, eight local Small updates and original LibriCSS ASR on 54 held-out utterances verified; long training workflow stored separately from automatic execution.',
                     remaining='Full Small/Large supervised training and held-out task evaluation. Unpublished task-specific normalization, kernel and RIR settings remain qualified.',
                     full_paper_reproduction=False)
            d['evidence']=list(dict.fromkeys(d.get('evidence',[])+[str(integrity),'results/logs/spatialnet_full_source_workflow/state.json',str(M/'spatialnet_eight_updates_libricss/summary.json'),str(M/'spatialnet_original_sim_transfer/summary.json')]))
            periodic=M/'spatialnet_first_periodic_libricss/summary.json'
            large=M/'spatialnet_large_eight_updates/summary.json'
            if large.is_file():
                d['state']+=' The full-source Large model has eight real updates and matched 54-utterance native ASR.'
                if str(large) not in d['evidence']:d['evidence'].append(str(large))
            if periodic.exists():
                d['state']=d['state'].replace('eight local Small updates','eight- and 100-update local Small checkpoints')
                if str(periodic) not in d['evidence']:d['evidence'].append(str(periodic))
            for cohort in ['first','all']:
                outcome=M/'spatialnet_thousand_updates_libricss'/cohort/'summary.json'
                if outcome.exists():
                    v=json.loads(outcome.read_text())
                    d['state']+=f" The fixed 1,000-update model has original oracle-utterance ASR for the {cohort} cohort ({v['utterances']} utterances)."
                    if str(outcome) not in d['evidence']:d['evidence'].append(str(outcome))
            for domain in ['spatialnet_author_demos','spatialnet_author_reverb']:
                outcome=M/domain/'summary.json'
                if outcome.exists():
                    d['state']+=' Independently rescored original published trained outputs: '+domain+'.'
                    if str(outcome) not in d['evidence']:d['evidence'].append(str(outcome))
        edit('baselines/spatialnet/status.json',spatial)
    import csv
    availability=Path('results/tables/baseline_dataset_availability.csv')
    with availability.open() as f: rows=list(csv.DictReader(f))
    for row in rows:
        if row['baseline']=='spatialnet':
            row['reason']='Full original training speech and native mixer verified. Early supervised checkpoints available. Complete training and task-specific original performance remain outstanding.'
            if row['dataset']=='libricss':
                row['status']='eight_and_100_update_Small_original_ASR_first_utterance_each_of_54_test_recordings' if (M/'spatialnet_first_periodic_libricss/summary.json').is_file() else 'eight_update_Small_original_ASR_first_utterance_each_of_54_test_recordings'
                if (M/'spatialnet_thousand_updates_libricss/first/summary.json').exists():row['status']='8_100_1000_updates_54_original_test_utterances_and_separate_live_confidence_policy'
                if (M/'spatialnet_thousand_updates_libricss/all/summary.json').exists():row['status']='1000_update_Small_original_ASR_all_4479_test_utterances_qualified_training'
            if row['dataset']=='mcorec':
                row['reason']+=' Local original input is mono.'
            if row['dataset']=='wolf':
                row['reason']+=' Local speaker-time labels and split absent. Synchronized central 8-channel array verified in 14 games.'
        dataset=row['dataset'];baseline=row['baseline']
        if baseline=='beyond_der' and dataset in ('libricss','notsofar'):
            row['status']='full_test_TA_three_objectives_and_EDA_local_150_epochs'
            row['reason']='Whole local test cohort with session-level mappings, native counts, NIST adjudication, 10-checkpoint averages and no original 80,000-hour pretraining.'
        if baseline=='patse':
            row['reason']='The 28-update physical-supervision pilot was evaluated on separate LOCATA and LibriReplay cohorts. The original task-trained checkpoint and original 50/6 hours are unverified.'
        if baseline=='raise':
            row['reason']='No original MMAR/MMAU reasoning questions or answers for this corpus. Qwen DIRECT, real Stable Audio and SAM-Audio components have separate task-specific evidence. Full paid routing remains deferred.'
        if baseline=='mca_dcf_ds':
            row['reason']='The author RTM, jointly trained MC and simulation teacher remain unverified. The local five-epoch reconstruction uses a separately optimized teacher.'
            if dataset=='libricss':row['reason']+=' All 60 local recordings have measured SC, predecessor NSD and spatial component outputs; the adapted-MCA paper result remains unverified.'
            if dataset=='notsofar':
                row['reason']+=' A six-update native MC pilot and matched oracle comparisons were scored on independent original simulation validation scenes.'
                kd=M/'notsofar_device_adaptation/test/scores_first_pair/KD.json'
                if kd.is_file():
                    row['status']='paired_original_test_device_SC_NSD_spatial_fusion_and_five_epoch_local_teacher'
                    row['reason']+=' Original test devices have organizer raw-speech Whisper scores and recording-specific real pseudo-label adaptation.'
        if baseline=='spatialnet' and dataset=='libricss' and (M/'spatialnet_author_demos/summary.json').exists():
            row['reason']+=' Independently rescored both original trained Small/Large streams on nine selected LibriCSS test anchors. The authors did not supply full-split outputs.'
        if baseline=='beyond_der' and dataset=='wolf':
            row['reason']='Local TA/EDA trained models exist. Official test split and speaker-time references are unavailable for these 14 games.'
        if dataset=='mcorec' and baseline in ('mca_dcf_ds','patse'):
            row['reason']+=' The central microphone is mono. Required inter-channel phase and array geometry are unavailable.'
        if dataset in ('libricss','notsofar','wolf') and baseline=='patse':
            row['reason']+=' Required synchronized target DOA and original target references have not been verified for this local dataset.'
        if dataset=='wolf' and baseline in ('mca_dcf_ds','patse','raise'):
            row['reason']+=' The eight array channels are synchronized. Reference speaker-time annotations and an official split were not found.'
        if row['dataset']=='wolf':
            row['reason']=row['reason'].replace('Local labels/split and inter-file synchronization authority absent.','Local speaker-time labels and split absent. Synchronized central 8-channel array verified in 14 games.')
    with availability.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    def figures(d):
        studies=[
            ('2','LibriCSS recording adaptation','mca_five_epoch_local_teacher/dev/failure_all/condition_effects.json'),
            ('2','LibriCSS 2100-update word errors','spatialnet_intermediate_dev/condition_2100/summary.json'),
            ('2','LibriCSS paired checkpoint word errors','spatialnet_intermediate_dev/condition_paired/summary.json'),
            ('3','RAMC reference tracks and participants TA','ramc_reference_counts/ta/summary.json'),
            ('3','RAMC reference tracks and participants EDA','ramc_reference_counts/eda/summary.json'),
            ('5','RSL all feasible physical subsets','phasecoder_rsl_test/channel_subsets/scores/summary.json'),
            ('5','RSL subset and common gain','phasecoder_rsl_test/channel_subsets/gain_interaction/summary.json'),
            ('10','RSL direction corrections and damage','phasecoder_rsl_test/confidence/summary.json')]
        for key,title,src in studies:
            path=M/src
            if path.is_file():
                fig=json.loads(path.read_text())['figure']
                assert (Path('results/figures')/(fig+'.pdf')).is_file()
                d[key][title]=fig
        if (M/'ramc_reference_counts/eda/summary.json').is_file():
            d['12']['status']='measured within-task cohorts with separate cost scopes'
            d['12']['reason']='Native task scores include complete registered test cohorts and original examples. Each measured RTF and GPU allocation has its own execution scope. Full seven-paper benchmark comparisons remain unavailable.'
        if (M/'spatialnet_intermediate_dev/condition_2100/summary.json').is_file():
            d['10']['status']='measured lexical, activity and direction damage in scoped experiments'
            d['10']['reason']='Stored observations distinguish exact-utterance loss, word errors, speaker assignment, activity loss and angular decision damage. Acoustic hallucination is not independently adjudicated across the full cohort.'
        for key,root in [('2','results/failure_analysis/notsofar_nsd_support'),('7','results/recovery_oracle/notsofar_sc_array')]:
            f=Path(root)/'summary.json'
            if f.is_file():d[key][f.parent.name]=json.loads(f.read_text())['figure']
        for condition in ['75-100','all']:
            if (M/'replay_steering_choice'/condition/'summary.json').is_file():
                for key in ['8','9']:d[key]['steering_choice_'+condition]='replay_steering_budget_'+condition.replace('-','_')
        d['4'].update(status='measured_same_recording_geometry_and_acoustic_recovery',
                      reason='Real full-source eSTOI, measured coordinates and playback references from the same recordings. No causal geometry or missed-word claim.',
                      figures=['locata_spatial_recovery','locata_acoustic_complementarity'])
        if (M/'beyond_der_voxconverse/summary.json').exists():d['3']['VoxConverse_original_test']='voxconverse_count_by_roster'
        if (M/'mca_original_simulation/spatial_oracle/summary.json').exists():
            d['5']['fixed_masks_same_source_channel_ablation']='mca_original_sim_spatial_masks'
            d['7']['three_subsets_two_mask_profiles']='mca_original_sim_spatial_masks'
        if (M/'replay_matched_actions/first32/qualitative_cases.json').exists():
            d['11']['LibriReplay_verified_words']='replay_verified_word_cases'
            d['10']['LibriReplay_word_recovery_damage']='replay_word_recovery_damage_first32'
        if (M/'mcorec_roster/summary.json').is_file():d['3']['MCoRec_test_participant_roster']='mcorec_target_roster'
        if (M/'replay_phrase_attribution/summary.json').is_file():d['10']['typed_cross_stream_phrase_errors']='replay_wrong_stream_phrases'
        if (M/'replay_processing_budget/summary.json').is_file():d['9']['LibriReplay_full_recording_word_edit_policies']='replay_budget_word_errors'
        if (M/'patse_replay_transfer/target_angle_summary.json').is_file():d['4']['actual_nearest_other_target']='replay_patse_nearest_angle'
        if (M/'spatialnet_selective_asr/damage_mechanism.json').exists():d['10']['live_confidence_reprocessing']='spatialnet_live_confidence_damage'
        if (M/'replay_proposed_phrases/summary.json').exists():d['10']['all_decoded_candidate_attribution']='replay_candidate_source_support'
        if (M/'mca_long_context/summary.json').is_file():d['5']['paired_mask_and_SCM_context']='mca_mask_and_covariance_context'
        for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
            f=M/'notsofar_channel_fusion'/cohort/'figure.json'
            if f.is_file():d['5']['NOTSOFAR_channel_subsets_'+cohort]=json.loads(f.read_text())['figure']
        if (M/'spatialnet_representation_ablation/figure.json').is_file():
            d['5']['frozen_SpatialNet_IPD_ILD_cross_narrow_band']='spatialnet_frozen_cue_ablation'
        if (M/'speaker_channel_choice/summary.json').is_file():
            for k in ['7','8','10']:d[k]['speaker_conditioned_subset_selection']='libricss_speaker_channel_choice'
        if (M/'notsofar_matched_acoustics/summary.json').is_file():
            for k in ['2','5','7']:d[k]['source_energy_and_overlap']='notsofar_target_acoustic_conditions'
        if (M/'speaker_channel_budget/summary.json').is_file():
            for k in ['8','9','10']:d[k]['matched_cost_per_speaker_and_turn']='libricss_shared_subset_budget'
        for c in ['dev/scores','test/scores_first_pair','test/scores']:
            for k,root,receipt in [('6','results/recovery_oracle/notsofar_native_actions','figure.json'),('10','results/failure_analysis/notsofar_separated_words','summary.json'),('10','results/failure_analysis/notsofar_word_consistency','summary.json'),('10','results/failure_analysis/notsofar_wearer_reference','summary.json'),('7','results/metrics/notsofar_joint_checkpoint','figure.json'),('11','results/failure_analysis/notsofar_separated_words','case.json')]:
                p=Path(root)/c/receipt
                if p.is_file() and json.loads(p.read_text()).get('figure'):
                    d[k][Path(root).name+'_'+c]=json.loads(p.read_text())['figure']
        if (M/'mca_joint_original_crops/source_evaluation.json').is_file():
            d['5']['joint_MCA_heldout_activity_and_training']='mca_joint_training_heldout_sources'
        if (M/'notsofar_matched_extractors/summary.json').exists():
            for k in ['6','7']:d[k]['matched_three_models_source_images']='notsofar_matched_extractor_sources'
        if (M/'spatialnet_author_demos/summary.json').exists():d['12']['author_Small_Large_on_original_LibriCSS']='spatialnet_published_stream_recognition'
        if (M/'notsofar_timed_asr/test/summary.json').exists():d['12']['continuous_raw_word_attribution']='notsofar_word_attribution'
        if (M/'notsofar_word_failure/summary.json').exists():d['10']['fixed_words_diarizer_damage']='notsofar_identity_word_coverage'
        if (M/'spatialnet_corpus_voice_choice/all/summary.json').exists():d['10']['full_acoustic_output_validation']='spatialnet_full_acoustic_verification'
        if (M/'spatialnet_demo_verification/summary.json').exists():d['10']['acoustic_speaker_verification']='spatialnet_published_target_verification'
        if (M/'spatialnet_transcript_consistency/all/summary.json').exists():d['2']['original_ASR_stream_choice']='spatialnet_full_transcript_consistency'
        if (M/'spatialnet_author_reverb/summary.json').exists():d['12']['author_Small_Large_on_real_REVERB']='spatialnet_published_reverb'
        if Path('results/failure_analysis/beyond_der_ami_concurrency/summary.json').exists():d['2']['AMI_true_concurrency']='ami_false_alarm_by_concurrency'
        d['6']['joint_LibriCSS_heatmap']='libricss_joint_activity_heatmap'
        d['7']['matched_acoustic_sources']='locata_acoustic_complementarity'
        d['8']['estimated_ID_control']='results/metrics/libricss_joint_failure/estimated_alignment_summary.json'
        if (M/'beyond_der_ami/summary.json').exists():d['12']['AMI_transfer']='beyond_der_ami_microphones'
    edit('results/figures/requested_figure_status.json',figures)
    def ex(d):
        paths={'A':['libricss_joint_failure/summary.json','beyond_der_ami/summary.json','patse_original_asr/activity_and_WER.json'],
               'B':['locata_arraydps/summary.json','locata_patse_paired_room/summary.json','wolf_spatial/summary.json'],
               'C':['libricss_joint_failure/estimated_alignment_summary.json','locata_patse_paired_room/summary.json','locata_acoustic_asr/verified_summary.json'],
               'D':['libricss_joint_failure/estimated_alignment_summary.json'],
               'E':['libricss_joint_failure/estimated_alignment_summary.json','locata_patse_paired_room/summary.json']}
        paths['A']+=['beyond_der_voxconverse/summary.json','beyond_der_ramc/summary.json','beyond_der_local/analysis_eda/summary.json','replay_verified_words/summary.json']
        paths['B']+=['mca_original_simulation/beamforming/summary.json','patse_replay_geometric/first_dialogue/acoustic_summary.json','phasecoder_rsl_test/first_two.json','phasecoder_rsl_test/whole_test_directory.json']
        paths['B']+=['mca_original_simulation/spatial_oracle/summary.json','patse_replay_transfer/target_angle_summary.json','mca_long_context/summary.json']
        paths['C']+=['replay_verified_words/summary.json','mca_original_simulation/spatial_oracle/summary.json']
        paths['E']+=['replay_verified_words/summary.json','beyond_der_local/analysis_eda/summary.json']
        paths['B']+=['phasecoder_rsl_test/gain_first12/summary.json','phasecoder_rsl_test/gain_pre_reset36/summary.json','phasecoder_rsl_test/gain_whole/summary.json']
        paths['E']+=['phasecoder_rsl_test/gain_first12/summary.json','phasecoder_rsl_test/gain_pre_reset36/summary.json','phasecoder_rsl_test/gain_whole/summary.json']
        for letter in 'ACE':paths[letter]+=['replay_matched_actions/first32/bounds/summary.json','replay_matched_actions/whole/bounds/summary.json']
        paths['A']+=['mcorec_roster/summary.json','beyond_der_aishell4/summary.json','beyond_der_alimeeting/summary.json']
        for letter in 'DE':paths[letter].append('replay_processing_budget/summary.json')
        for letter in 'CE':paths[letter].extend(['replay_phrase_attribution/summary.json','spatialnet_first_periodic_libricss/summary.json'])
        paths['A']+=['beyond_der_dihard_sample/summary.json','beyond_der_local/nist_all_local/summary.json','beyond_der_ramc_repack/summary.json']
        paths['E']+=['replay_proposed_phrases/summary.json']
        for key in 'CDE':paths[key].append('spatialnet_selective_asr/summary.json')
        for key in 'BCDE':paths[key].extend(steering_results())
        for key in 'ACDE':paths[key]+=['spatialnet_thousand_updates_libricss/first/summary.json','spatialnet_thousand_updates_libricss/all/summary.json']
        paths['B'].append('spatialnet_representation_ablation/summary.json')
        for key in 'BCE':paths[key].append('notsofar_matched_extractors/summary.json')
        for key in 'ACE':paths[key].extend(['notsofar_timed_asr/test/summary.json','notsofar_organizer_asr/test/summary.json','notsofar_word_failure/summary.json'])
        for key in 'ACE':paths[key].extend(['spatialnet_author_demos/summary.json','spatialnet_demo_verification/summary.json','spatialnet_transcript_consistency/first/summary.json','spatialnet_transcript_consistency/all/summary.json','spatialnet_corpus_voice_choice/first/summary.json','spatialnet_corpus_voice_choice/all/summary.json'])
        paths['A']+=['ramc_reference_counts/ta/summary.json','ramc_reference_counts/eda/summary.json','ramc_official_member_identity/complete.json']
        for letter in 'AE':
            paths[letter]+=['mca_five_epoch_local_teacher/dev/failure_all/condition_effects.json','spatialnet_intermediate_dev/condition_2100/summary.json','spatialnet_intermediate_dev/condition_paired/summary.json']
        for letter in 'BC':
            paths[letter]+=['phasecoder_rsl_test/channel_subsets/scores/summary.json','phasecoder_rsl_test/channel_subsets/gain_interaction/summary.json']
        paths['E']+=['phasecoder_rsl_test/confidence/summary.json']
        paths['D']+=['native_compute/summary.json','native_compute/arraydps_repeatability.json','notsofar_native_whisper/test/timing_10_meetings/summary.json','notsofar_native_whisper/test/timing_80_meetings/summary.json']
        paths['A']+=['beyond_der_simulation_audit/frozen_evaluation/summary.json']
        for letter in 'ACE':
            paths[letter].append('spatialnet_eight_updates_libricss/summary.json')
        for letter in 'BC':
            paths[letter].append('spatialnet_original_sim_transfer/summary.json')
        scope={'A':'Measured activity, counting, original ASR and disruption on named test partitions',
               'B':'Measured channel, mask, covariance, geometry and representation comparisons on eligible arrays',
               'C':'Matched activity, acoustic and identifiable lexical recovery under separate criteria',
               'D':'Measured-stage budget replays for activity and word edits with fixed and oracle selection',
               'E':'Measured losses of activity, word accuracy, direction decisions and cross-stream phrase attribution'}
        for name,files in paths.items():
            d[name]['matched_source_followup']={str(M/p):digest(M/p) for p in files if (M/p).exists()}
            d[name]['status']=scope[name]
            d[name]['complete_requested_scope']=False
        d['B']['remaining_full_scope']='Trained feature-removal ablations and exact original model conditions. Whole-source LOCATA geometry/quality pairs now exist.'
    edit('results/observations/experiment_status.json',ex)


def update_audit(d):
    files=['locata_arraydps/summary.json','locata_patse_paired_room/summary.json','arraydps_author_examples/summary.json',
           'libricss_joint_failure/summary.json','libricss_joint_failure/estimated_alignment_summary.json',
           'patse_paired_room_supervision/completion.json','patse_original_asr/activity_and_WER.json','beyond_der_ami/summary.json',
           'locata_acoustic_asr/verified_summary.json','locata_acoustic_asr/scored_sentences.json','wolf_spatial/summary.json','respeaker_geometry/summary.json','phasecoder_rsl/first_four.json','phasecoder_rsl_test/first_two.json','phasecoder_rsl_test/whole_test_directory.json','replay_utterance_references/summary.json','beyond_der_voxconverse/summary.json','beyond_der_ramc/summary.json','patse_replay_transfer/summary.json','replay_verified_words/summary.json','beyond_der_local/analysis_eda/summary.json','replay_array_pose/summary.json']
    files+=['mca_original_simulation/summary.json','mca_original_simulation/beamforming/summary.json','mca_original_simulation/spatial_oracle/summary.json','patse_replay_geometric/first_dialogue/acoustic_summary.json','patse_replay_geometric/first_dialogue/lexical_summary.json']
    files+=['replay_matched_actions/first32/bounds/summary.json','replay_matched_actions/whole/bounds/summary.json','native_compute/deterministic_backend/summary.json','beyond_der_aishell4/summary.json','beyond_der_alimeeting/summary.json']
    files+=['phasecoder_rsl_test/gain_first12/summary.json','phasecoder_rsl_test/gain_pre_reset36/summary.json','phasecoder_rsl_test/gain_whole/summary.json','native_compute/summary.json','native_compute/arraydps_repeatability.json','beyond_der_pretraining_native_pilot/completion.json','beyond_der_simulation_audit/frozen_evaluation/summary.json']
    files+=['patse_replay_transfer/target_angle_summary.json','wolf_archive_annotations/summary.json','mcorec_roster/summary.json','spatialnet_first_periodic_libricss/summary.json','replay_phrase_attribution/summary.json','replay_processing_budget/summary.json','beyond_der_local/nist_all_local/summary.json','beyond_der_ramc_repack/summary.json','spatialnet_eight_updates_libricss/summary.json','spatialnet_original_sim_transfer/summary.json']
    files+=['beyond_der_dihard_sample/summary.json','mca_long_context/summary.json','spatialnet_selective_asr/summary.json','replay_proposed_phrases/summary.json']
    files+=['spatialnet_thousand_updates_libricss/first/summary.json','spatialnet_thousand_updates_libricss/all/summary.json']
    files.extend(['notsofar_matched_extractors/summary.json','spatialnet_representation_ablation/summary.json'])
    files.extend(['notsofar_timed_asr/dev/summary.json','notsofar_timed_asr/test/summary.json','notsofar_organizer_asr/test/summary.json','notsofar_word_failure/summary.json'])
    files.extend(['spatialnet_author_demos/summary.json','spatialnet_author_reverb/summary.json','spatialnet_demo_verification/summary.json','spatialnet_transcript_consistency/first/summary.json','spatialnet_transcript_consistency/all/summary.json','spatialnet_corpus_voice_choice/first/summary.json','spatialnet_corpus_voice_choice/all/summary.json'])
    verified=[M/p for p in files+steering_results() if (M/p).exists()]+[Path('docs/sources/original_assets_20261122/index.json')]
    if Path('results/logs/spatialnet_complete_source_integrity.json').exists():verified.append(Path('results/logs/spatialnet_complete_source_integrity.json'))
    d['completed_followup_evidence'].update({str(p):digest(p) for p in verified})
    d['qualified_training_workflows']={'SpatialNet':'results/metrics/spatialnet_full_source_recovery/status.json','PATSE':'results/metrics/patse_full_dialogue_recovery/state.json' if (M/'patse_full_dialogue_recovery/state.json').is_file() else 'results/metrics/patse_full_dialogue_pass/state.json','serial_experiments':'results/logs/serial_experiments/state.json','source_archives':'results/logs/source_archives/state.json'}
    d['latest_added_work']+=['LOCATA real measured coordinates, blind separation and matched source scores; comparison with limited supervised PATSE. Official ArrayDPS example rescoring.',
        'Five-action LibriCSS activity recovery under independent TA matching and predicted identity alignment; all 4479 paired records.',
        'PATSE actual paired-room optimization, full LibriReplay clean-source ASR, official DNS/LibriSpeech 3360-scene simulation plan.']
    if (M/'beyond_der_ami/summary.json').exists():d['latest_added_work'].append('96 full AMI meeting/profile/channel outputs independently checked with NIST md-eval.')
    if Path('results/logs/spatialnet_complete_source_integrity.json').is_file():
        d['latest_added_work'][0]='Both complete LibriSpeech training archives and 132553 locally decoded FLACs verified. Eighth and 100-update native Small checkpoints, held-out Kaldi ASR on 54 utterances and original-simulation representation probes verified. Full training remains open.'
    d['latest_added_work'].extend(['Original simulation generator and EEND-TA native pilot, full VoxConverse test, local initializer diagnostics.',
        'RSL test localization transitions, real PATSE word recovery and damage cases, and sampled lower/upper temporal ambiguity bounds.',
        'Production model operation ledgers, same-seed default and deterministic ArrayDPS repeats.'])
    d['experiment_status_sha256']=digest('results/observations/experiment_status.json')
    return d


if __name__=='__main__':register()
