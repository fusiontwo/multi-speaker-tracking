"""Evidence from completed follow-up work; running jobs never become results."""
import json
from pathlib import Path

from reportlab.platypus import PageBreak


def read(path):
    return json.loads(Path(path).read_text())


def completion_followup(r):
    r.flow.append(PageBreak())
    r.h('Follow-up: native adaptation features and connected PATSE')
    a = read('results/logs/adaptation_features_validation.json')
    r.p(f"All {a['recordings']} LibriCSS recordings now have actual generated-waveform native Kaldi feature extraction: {a['mixtures']:,} mixtures, {a['native_frames']:,} frames, and {a['training_windows']:,} original 800-frame / 400-hop training windows. Independent validation checks waveform and feature provenance, every window and enrollment ordering. The {a['independent_full_frontend_bitwise_parity_examples']:,} common development examples have bitwise-identical features and labels under both enrollment profiles. No resampled feature concatenation substitutes for waveform feature extraction.")
    r.p('The per-mixture i-vector profile succeeds on 2,100 development mixtures and fails on all 400 mixtures of development recording 003 because at least one pseudo-speaker has no usable enrollment. Failed enrollment is not replaced by a zero or invented vector. The complete 25,026-mixture profile instead reuses the corresponding source-session estimated i-vectors; this is an explicit enrollment difference, not an established original-paper recipe. The five-epoch KD driver requires an independently trained teacher and retains original loss terms and full windows. That training is not complete: the available copied SC initialization is not accepted as an independent teacher. Test-derived adaptation features remain recording-local and cannot be pooled into a global supervised training corpus. Evidence: docs/mca_native_adaptation_features.md and results/logs/adaptation_features_validation.json.')
    p = read('results/logs/patse_connected_network_validation.json')
    r.p(f"PATSE now has a connected {p['parameters']:,}-parameter reconstruction: strict original TIGER encoder/FFI backbone, MCFF, all-pair DOA-guided bandwise spatial attention, FiLM conditioner and a single-target gated complex-mask decoder. A real four-second, four-channel LOCATA input produces shape {p['output_shape']} and finite gradients through the connected modules. The measured midpoint direction is explicitly oracle. Changing it to its opposite changes the output by maximum {p['max_counterfactual_output_difference']:.6g}; this is conditioning sensitivity, not localization or extraction quality. Original FFI activation recomputation is bitwise forward/backward equivalent under restored dropout RNG.")
    r.p('Unpublished convolution widths/kernels and attention details are explicit reconstruction choices. The target head removes the original across-source sum-to-one constraint, which would force a one-source mask to reproduce the mixture; it is newly initialized, not a trained PATSE checkpoint. The optimizer probe minimizes output energy only to check graph connectivity because this fixture lacks a verified aligned target. It is not Eq.12–14 supervised training. No separation score is claimed. Peak allocation and runtime are preserved but shared-GPU execution is not a controlled efficiency comparison. Evidence: docs/specs/patse.md, patse_connected_network_validation.json and patse_checkpointing_parity.json.')
    session=read('results/metrics/patse_session_validation/summary.json')
    r.p(f"A separate complete-recording software run executes two 4 s windows with 2 s overlap and retains all {session['input_samples']:,} resampled input samples, including the tail omitted by localization frames. Fixed target identities are concatenated without permutation matching. Midpoint overlap cuts and right zero padding are explicit unpublished seam choices. Every real output sample is covered exactly once. This closes chunk plumbing, not trained extraction, VAD or ASR evaluation. Evidence: results/metrics/patse_session_validation/.")

    r.h('Follow-up: RAISE original model access and executed paths')
    g = read('results/metrics/raise_imagination_validation/summary.json')
    r.p(f"Stable Audio Open 1.0 access is now authorized and its pinned original checkpoint was strictly loaded. The actual 50-step, CFG 7 backend generated {g['output_shape']} samples at {g['sample_rate']:,} Hz. The official configured sample length is used with a five-second condition, then the first five seconds are retained; the sampler/trim choice is disclosed. The float WAV is retained without clipping (peak absolute sample {g['maximum_absolute_sample']:.3f}). Runtime including load was {g['runtime_seconds_including_model_load']:.2f} s in a shared-GPU component test. Semantic fidelity and dataset accuracy were not measured.")
    bpath = Path('results/metrics/raise_imagination_branch/summary.json')
    if bpath.exists():
        b = read(bpath)
        r.p(f"An explicit IMAGINE component fixture also ran original Qwen candidate validation and contextual inference. Requested branch {b['requested_branch']}; effective branch {b['effective_branch']}; generated references {b['generated_references']}. Recorded fallback: {b['fallback_reason']}. The response is retained verbatim rather than repaired using the answer key. This fixture tests the control flow; it does not execute the GPT router or establish an IMAGINE accuracy gain. The reconstructed prompts, strict parser and 128-token candidate limit may contribute to this failure, so it cannot be assigned solely to the model.")
    sam = Path('results/metrics/raise_extraction_validation/summary.json')
    if sam.exists():
        s = read(sam)
        r.p(f"The original SAM-Audio-large EXTRACT component actually executed after an original Qwen target description. Effective branch {s['effective_branch']}; extracted RMS {s['extracted_rms']:.6g}; output {s['output_samples']:,} samples at {s['sample_rate']:,} Hz. Target-plus-residual relative mixture error {s['mixture_sum_relative_residual']:.6g} is a consistency diagnostic, not a separation-quality score. Original Qwen reasoning consumed the selected evidence. No answer key was read, router call was made or dataset accuracy claimed. The exact full-weight placement, original DiT numerical parity, configuration choices, stage runtimes and output hashes are saved in raise_extraction_validation. Float32 CPU offload preserves all original DiT blocks; external optional rankers/span models are not used by the explicitly selected one-candidate/no-predicted-span path. RAISE does not specify these SAM settings.")
        case=Path('results/failure_analysis/raise_extraction_case/analysis.json')
        if case.exists():
            c=read(case)
            r.h('Diagnostic case: energy acceptance does not certify correct reasoning',2)
            r.p(f"Research question: does accepting non-silent extracted audio ensure correct downstream reasoning? Setup: the fixed, text-rule-selected 16-second component fixture; the answer key was accessed only after inference completed. Quantitative evidence: RMS {c['extracted_rms']:.5f} exceeds the disclosed 0.01 gate, but the final answer is {c['extract_answer']['text']!r} and the released reference is {c['reference_answer']!r}. The original DIRECT response is also incorrect. Therefore this is neither recovery of a correct answer nor damage to a previously correct one. One case establishes a counterexample to a guarantee, not a population failure rate.")
            r.fig('raise_extraction_single_case')
            r.p('Interpretation and system-design hypothesis: energy alone verifies non-silence; a future verification module may need independent checks of target relevance and downstream evidence. Existing-method insufficiency here is limited to that gate, not a demonstrated failure of full RAISE: the GPT router was not run. Alternative explanations include the reconstructed prompt, the upstream Qwen description, the unconfirmed SAM configuration and ambiguity of the original question. No clean-source, source-activity or hallucination annotation exists. The figure is a measured acoustic diagnostic, not a ground-truth separation assessment. Supporting data: results/failure_analysis/raise_extraction_case/analysis.json and plot_inputs.npz.')
    else:
        r.p('SAM-Audio-large access is now authorized; its actual upstream weight is checkpoint.pt, not model.safetensors. Weight acquisition and original dependency/runtime integration are tracked separately from completed extraction. No SAM extraction performance is claimed without a completed execution record. GPT-4o-mini API authentication and original author prompts remain separate full-agent requirements. Large original checkpoints downloaded to /dev/shm are volatile: acquisition records pin revisions and checksums for re-download after reboot.')

    r.h('Follow-up: full-size Beyond DER local training')
    state = read('results/logs/beyond_der_local_workflow.json')
    r.p('The full 13,147,905-parameter EEND-TA reconstruction is trained on 128 actual MCoRec/NOTSOFAR train recordings with 61 separate development recordings. Baseline and hybrid alpha=1 use identical seed, data and 150-epoch budgets. The alpha=2 continuation starts from the averaged alpha=1 model and has an additional 150-epoch budget; it is not an equal-total-compute comparison. Original 80,000-hour pretraining is absent. Full-record feature caching and per-record gradient accumulation are explicit local implementation choices. These runs are supplementary local training, not the original pretrained experiment.')
    r.p('Workflow state at report generation: '+state['stage']+' / '+state['status']+'. Exact commands and timestamps are retained in results/logs/beyond_der_local_workflow.json and per-stage receipts. Waiting or running states do not certify completed training, convergence, testing or analysis.')
    if Path('results/logs/beyond_der_training_interruption_audit.json').exists():
        r.p('Execution interruption: the alpha=2 stage stopped after epoch 83. The separate continuation restores the saved model, optimizer, training generator and CPU/CUDA RNG states, and verifies the same 189 cached feature/label tensors before epoch 84. Interrupted and resumed supervisor receipts are retained separately; no successful exit is invented for the interrupted process. A complete 150-epoch trace and successful continuation/evaluation receipts are required for the results below. Bitwise equivalence to an unexecuted uninterrupted run is not asserted. Details: results/logs/beyond_der_training_interruption_audit.json.')
    r.p('Before held-out inference, configs/beyond_der_local_evaluation.json freezes recording selection, thresholds, averaging and scoring. The intended test cohort is 129 NOTSOFAR meetings and 54 LibriCSS recordings; MCoRec test labels are unavailable. Diarization uses session-level assignment, zero collar and included overlap; EEND inputs use explicit arithmetic mono downmix. No clean reference or spatial label is invented. Only finished evaluation/analysis artifacts can support numerical results.')
    curve='beyond_der_local_learning_triple' if Path('results/figures/beyond_der_local_learning_triple.png').exists() else 'beyond_der_local_learning_pair'
    if Path('results/figures/'+curve+'.png').exists():
        r.fig(curve)
    averaging=Path('results/metrics/beyond_der_local/averaging_diagnostic_baseline_hybrid_alpha1.json')
    if averaging.exists():
        a=read(averaging)
        rows=[]
        for profile in a['profiles']:
            best,average=profile['checkpoints']
            rows.append([profile['profile'],f"{100*best['development_DER']:.2f}%",f"{100*average['development_DER']:.2f}%",f"{100*profile['averaged_minus_best_dev_DER']:.2f} points"])
        r.table(['Objective','Best single Dev DER','Averaged Dev DER','Change'],rows,[123,123,123,124])
        r.p('Post-hoc Dev-only diagnostic: all 61 cached development feature/label tensors reproduce their original hashes, and both selected single-checkpoint DER values reproduce the saved training validation exactly. Averaging is therefore an observed contributor to poorer local predictions, not assumed benign. This does not isolate BatchNorm, weight trajectory or pretraining as the mechanism. The frozen averaged Test predictions and checkpoint-selection policy are unchanged; no better-looking Test variant is substituted. Missing original pretraining and the explicit local batch/frontend choices remain confounds for attributing these results to the published method. Supporting file: averaging_diagnostic_baseline_hybrid_alpha1.json.')
    comparison_names=['triple'] if Path('results/metrics/beyond_der_local/analysis_triple/summary.json').exists() else ['pair']
    for name in comparison_names:
        path = Path('results/metrics/beyond_der_local')/('analysis_'+name)/'summary.json'
        if path.exists():
            s = read(path)
            r.h('Completed local comparison: '+name,2)
            rows=[]
            for row in s['summary']:
                der=row['DER_MI_FA_CF']
                rows.append([row['dataset'],row['profile'],row['sessions'],
                    f"{100*der['value'][0]:.2f}%",
                    f"[{100*der['ci_low'][0]:.2f}, {100*der['ci_high'][0]:.2f}]",
                    f"{row['first_stop_count_MAE']['value'][0]:.3f}"])
            r.table(['Dataset','Objective','Sessions','DER','95% cluster CI (%)','Count MAE'],rows,[74,100,53,60,113,93])
            for comparison in s['activity_complementarity']:
                r.p(f"{comparison['dataset']}: {comparison['initial_misses']} baseline activity misses; oracle activity recovery {comparison['oracle_activity_recovered']}, observed best fixed {comparison['observed_best_fixed_recovered']}, gap {comparison['oracle_gap']}. Each independent diarizer receives its own session-level GT assignment for analysis only. These are activity recoveries, not verified words or source extraction.")
            if len(s['profiles'])==2:
                r.p('This two-objective comparison has only one alternative recovery action. Its zero oracle gap is therefore structural and cannot establish an absence of model complementarity. The three-objective comparison, when completed, has two alternative actions.')
            for suffix in ('performance','speaker_duration','overlap','counting'):
                figure='beyond_der_local_'+name+'_'+suffix
                if (Path('results/figures')/(figure+'.png')).exists():
                    r.fig(figure)
            observations=Path('results/observations')/('beyond_der_local_'+name+'.json')
            conditions=Path('results/failure_analysis')/('beyond_der_local_'+name)/'summary.json'
            if conditions.exists():
                c=read(conditions)
                r.p(f"Additional failure ledger: {c['rows']} condition/profile rows cover total and concurrent speaker counts, utterance length, overlap duration, first appearance, insertion time and reappearance gap. Every eligible reference utterance is accounted for in each applicable partition. The original error definitions and predictions are unchanged. These extra descriptive bins were defined after the initial Test comparison and are explicitly exploratory, not pre-registered causal tests. Rates, sample counts and parent-cluster intervals are saved in {conditions.parent}/conditions.csv. No unavailable SNR, source-location or ASR labels are filled in.")
            if observations.exists():
                observation=read(observations)
                r.h('Local observation: DER and counting can disagree',2)
                r.p('Research question: does reducing diarization error imply better speaker discovery? Setup: the identical local training and held-out cohorts above; comparison of frozen outputs without retuning. Quantitative evidence below is the paired change relative to the decoupled objective, with 95% parent-cluster intervals. Negative DER and negative count-MAE changes are favorable.')
                rows=[]
                for row in observation['paired_comparisons']:
                    der=row['DER_MI_FA_CF_difference'];count=row['count_MAE_difference']
                    rows.append([row['dataset'],row['comparison'].replace(' minus baseline',''),
                        f"{100*der['value'][0]:.2f} [{100*der['ci_low'][0]:.2f}, {100*der['ci_high'][0]:.2f}]",
                        f"{count['value'][0]:.2f} [{count['ci_low'][0]:.2f}, {count['ci_high'][0]:.2f}]"])
                r.table(['Dataset','Objective','DER change (points), 95% CI','Count MAE change, 95% CI'],rows,[70,103,160,160])
                r.p('Interpretation: alpha=1 lowers time-weighted DER in both datasets, yet increases count error in NOTSOFAR and decreases it in LibriCSS. The NOTSOFAR comparison is a counterexample to treating lower DER as sufficient evidence of better counting. Reduced missed time coexists with increased false alarm and confusion. Supporting figures: the performance and counting panels above; full error-component differences and count distributions are retained in '+str(observations)+'.')
                r.p('Why a DER-only criterion is insufficient: it does not directly constrain recording-level count error or identity discovery. System-design hypothesis: evaluate missed identities, count calibration and confusion jointly before defining a recovery trigger. This is not evidence that the original pretrained Beyond DER method is deficient. Alternative explanations include missing pretraining, reconstructed frontend/batch choices and the independently observed checkpoint-averaging degradation. Intervals describe corpus sampling for one seed, not training variability or simultaneous multiple-comparison coverage. LibriCSS has only nine independent parents. No scheduler novelty, lexical recovery or causal mechanism is established.')
            calibration=Path('results/metrics/beyond_der_local')/('calibration_'+name)/'summary.json'
            if calibration.exists():
                c=read(calibration)
                r.h('Exploratory confidence diagnostic: ordered existence queries',2)
                r.p('The saved nine existence probabilities per recording are graded against ordered count targets: rank k is positive when the reference count is at least k. This does not test confidence in a word, separated source or correctly assigned identity. Ten equal-width bins were added after the initial Test comparison; no prediction threshold or policy is retuned. Bootstrap draws keep all correlated queries within their recording and parent session.')
                rows=[]
                for row in c['summary']:
                    b=row['Brier']
                    rows.append([row['dataset'],row['profile'],str(row['recordings']),
                        f"{b['value'][0]:.3f} [{b['ci_low'][0]:.3f}, {b['ci_high'][0]:.3f}]",f"{row['ECE_equal_width_10_bins']:.3f}"])
                r.table(['Dataset','Objective','Recordings','Brier score, 95% CI','10-bin ECE'],rows,[70,103,65,155,100])
                r.fig('beyond_der_local_'+name+'_calibration')
                r.p('Calibration depends on dataset and objective in these local runs. The observed discrepancy motivates checking confidence against the intended decision before using it as a recovery trigger; it does not validate a confidence-based scheduler. ECE is descriptive and bin-dependent. LibriCSS always has eight reference speakers, so its reliability diagram cannot establish generalization across counts. Original pretraining, one-seed and reconstruction limits still apply. Raw query probabilities, targets, bin support and source hashes are retained in '+str(calibration.parent)+'.')
