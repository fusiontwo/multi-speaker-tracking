"""Final model/component table of the 2026-12-02 directives (8 models; PhaseCoder and SPATEX split by component).

Rows: one per model, and for PhaseCoder (6M / 1.5M official / 1.5M independent retrain / LLM official / substitute LLM) and SPATEX
(variable-array / fixed-4 official / fixed-4 independent retrain) one per component, as the 10-hour directive (11) asks.
Fields: the 20 fields of the 05:00 directive plus the 10-hour directive's per-model fields (previous status, what is new, whether
training / inference really ran in this directive, steps and data scale, GPU hours, resume command, remaining components).
'result_origin' says whether the numbers are reused from before the 10-hour directive (commit dcfa171c6) or newly produced.

Descriptive fields are written here from the records named in each row (RESEARCH_BASELINE_STATUS.md, evidence/inputs/*.json,
PROTOCOL.md). The numeric difference fields are computed from the result tables, never typed:
  STRICT rows        master_evaluation.csv (status PASS)                      community, diarizen, dixtral, dicow
  PAPER-FAITHFUL     research_baseline/paper_faithful/<model>_20261202.csv   spatex, lseend, nemotron, phasecoder
Output: research_baseline/paper_faithful/FINAL_MODEL_TABLE_20261202.csv
Usage: python3 recipes/final_model_table_20261202.py
"""
import csv
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
PF = base / 'research_baseline/paper_faithful'
OUT = PF / 'FINAL_MODEL_TABLE_20261202.csv'
FIELDS = ['model', 'component', 'five_level_status', 'training_validation', 'full_training_estimate', 'implementation_status', 'paper_faithful_status', 'strict_status', 'previous_status',
          'result_origin', 'new_this_run', 'training_run', 'inference_run', 'steps_and_data_scale', 'official_checkpoint',
          'official_dataset', 'evaluation_conditions', 'paper_performance', 'our_performance', 'absolute_difference',
          'relative_difference', 'deviations_from_official', 'independent_verification', 'gpu_hours_this_run', 'peak_vram',
          'latency', 'rtf', 'supported_speakers', 'input_output_format', 'rerun_command', 'resume_command',
          'remaining_components', 'limitations', 'parameters_by_checkpoint', 'checkpoint_bytes_by_checkpoint', 'model_size_receipts']
REUSED = 'reused (results unchanged since dcfa171c6; not re-run in the 10-hour directive)'
NEW = 'new (10-hour directive, 2026-12-02 10:00-20:00 KST)'
READY_UNCHANGED = dict(
    component='full system (Strict scope)', result_origin=REUSED,
    new_this_run='nothing (protected by the directive: no change of code, checkpoint, scope, master, frozen manifest, binding, criteria or result; no re-inference, no re-audit)',
    training_run='no', inference_run='no', steps_and_data_scale='n/a (official checkpoint)', gpu_hours_this_run='0',
    resume_command='n/a', remaining_components='none in the approved scope')


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summarise(pairs, unit):
    """pairs: (paper, ours). Returns the absolute-difference range and the largest relative difference."""
    pairs = [(p, o) for p, o in pairs if p is not None and o is not None]
    assert pairs
    d = [o - p for p, o in pairs]
    r = [100 * (o - p) / p for p, o in pairs if p]
    return ('%d cells: %+.3f .. %+.3f %s (max |d| %.3f)' % (len(d), min(d), max(d), unit, max(abs(x) for x in d)),
            'max |rel| %.2f %%' % max(abs(x) for x in r))


def master(model):
    rows = [r for r in csv.DictReader(open(base / 'master_evaluation.csv')) if r['model'] == model and r['status'] == 'PASS']
    return summarise([(num(r['published_score']), num(r['environment_a_score'])) for r in rows], 'points')


def pf(name, keep, unit, paper='paper_value', ours='ours_A'):
    if not (PF / name).is_file():
        return 'PENDING (%s not written yet)' % name, ''
    rows = [r for r in csv.DictReader(open(PF / name)) if keep(r)]
    return summarise([(num(r[paper]), num(r[ours])) for r in rows], unit)


def pending(model, component):
    return dict(model=model, component=component, diff=None, absolute_difference='PENDING', relative_difference='PENDING',
                implementation_status='PENDING')


ROW_SPATEX_FIXED4_RETRAIN = dict(
    model='SPATEX', component='fixed-4 model, INDEPENDENT RETRAIN (reduced scale, 750 steps) - not the paper\'s 97.pt',
    diff=lambda: pf('spatex_fixed4_20261202.csv', lambda r: r['ours_A'] != '', 'metric units'),
    implementation_status='IMPLEMENTATION COMPLETE as a reduced-scale retrain (official trainer + activation-checkpointing overlay proven equivalent; trained, evaluated); paper cells not reproduced',
    strict_status='n/a (never Strict: own weights)', paper_faithful_status='no (0.6 % of the paper\'s training)',
    previous_status='HARDWARE-BLOCKED (official training step OOM on 16 GB)', result_origin=NEW,
    new_this_run='OOM cause found (6 blocks x ~2.7 GiB activations, ~17.3 GiB per step); per-block activation-checkpointing overlay outside the official tree, '
                 'proven equal to the official model (outputs, loss, gradients) -> 4.72 GiB per training step; 2-epoch reduced retrain; evaluation with the variable-array commands and metrics',
    training_run='yes: 2 epochs, 3,600 + 2,400 scenes = 6,000 scenes, 750 optimizer steps (paper 100 epochs = 1,000,000 scenes, 125,000 steps); val SI-SNRi -2.671 -> -2.381 dB; selected epoch 1 by the registered rule',
    inference_run='yes: run_testsets --paper_metrics and eval_doa_preservation (offsets 0/5/10/15 deg) on the released 1_4ch_fixed set (500 scenes), installation A only',
    steps_and_data_scale='750 of 125,000 optimizer steps (0.60 %); 6,000 of 1,000,000 training scenes; stage gates (master directive): overlay == unpatched over two optimizer steps (bitwise); tiny-set Gate 3 NOT PASS after 1,896 steps (train SI-SNRi +9.11 dB, DOA switch 3/16 vs released 85.pt 15/16)',
    official_checkpoint='no (own weights; official trainer and config; 97.pt unreleased)', official_dataset='yes: released 1_4ch_fixed (500 scenes)',
    evaluation_conditions='same commands and metric definitions as the variable-array rows',
    paper_performance='Table 3 fixed-4: SI-SNRi 13.22, dIPD 0.627, dITD 4.75; Figure 2 fixed-array: SI-SNRi 13.238 / 11.423 / 6.468 / 1.279 and DOA drift 2.070 / 2.507 / 4.241 / 7.142 at cue error 0/5/10/15 deg',
    our_performance='SI-SNRi -2.219, dIPD 0.918, dITD 42.63; Figure 2 SI-SNRi -2.218 / -2.212 / -2.229 / -2.222, drift 15.07 / 15.15 / 15.58 / 16.16 (installation A); '
                    'per scene vs the authors\' fixed-4 export: mean |d| 15.64 dB SI-SNRi, 40.0 us dITD',
    deviations_from_official='activation checkpointing per block (training-only overlay, equivalence shown); 2 epochs instead of the release schedule; epoch 0 held the lease 75 min (> 60-min rule, disclosed)',
    independent_verification='overlay equivalence (outputs, loss, gradients equal to the official model); official tree clean after training; '
                             'independent CPU re-score (official pact.inference CPU path, torch 2.4.1 fp32, own float64 numpy SI-SNR) on 25 scenes: SI-SNRi mean |d| 0.00055 dB, max 0.0017 dB vs the GPU evaluation '
                             '(evidence/inputs/spatex-fixed4-independent-20261202.json); no installation-B GPU run',
    gpu_hours_this_run='~2.7 (164 lease-min: training 75.4 + 55.4, eval 2.3 EXCLUSIVE + 18.9 L, profiling/throughput 11.7; the 10-min dITD check is counted in the variable-array row)',
    peak_vram='4.72 GiB per training step; segment peak 8.55 GiB allocated / 9.43 GiB reserved (validation); unpatched official step ~17.3 GiB',
    latency='offline (whole 2 s scene)', rtf='not measured for the retrain', supported_speakers='one target per call, 4 fixed microphones',
    input_output_format='4-channel 8 kHz WAV + oracle target DOA -> 4-channel target estimate',
    rerun_command='SPATEX_RETRAIN_EPOCHS=2 bash recipes/spatex_fixed4_retrain_20261202.sh; bash recipes/spatex_fixed4_eval_20261202.sh; .artifacts/env/spatex-gpu/bin/python -I recipes/spatex_fixed4_collect_20261202.py',
    resume_command='SPATEX_RETRAIN_EPOCHS=2 setsid nohup bash recipes/spatex_fixed4_retrain_20261202.sh >> .artifacts/outputs/spatex-fixed4-retrain-20261202/run/driver.log 2>&1 < /dev/null & (skips epochs whose checkpoint exists)',
    remaining_components='DOA-based target selection not yet learned (Gate 3); full-scale training (~226 GPU-h, ~9.4 days, 5.6 GB checkpoints; one epoch ~2.26 h needs a dedicated GPU window or a mid-epoch checkpoint add-on) or the authors\' 97.pt',
    limitations='never read as the paper\'s fixed-array model; 0.6 % training gives negative SI-SNRi')
ROW_PHASECODER_1P5M_RETRAIN = dict(
    model='PhaseCoder', component='1.5M encoder, INDEPENDENT RETRAIN (reduced scale) - registered model did not learn localization',
    diff=lambda: pf('phasecoder_1p5m_20261202.csv', lambda r: r['condition'].startswith('RAW') and r['ours_A'] != '', 'deg / %'),
    implementation_status='INCOMPLETE (implementation, training and registered evaluation complete; the model did not learn localization, so the paper row is not reproduced)',
    strict_status='n/a (never Strict: own weights)', paper_faithful_status='no (reduced-scale independent retrain; failed to learn azimuth)',
    previous_status='INCOMPLETE (not trained)', result_origin=NEW,
    new_this_run='paper-based data generator (pyroomacoustics image source, 3-8 mics in a 7-18 cm ball, LibriSpeech train-clean-100, ESC-50 distractors), '
                 'pristine official 7db2e47c model code at the Small size (1,533,253 parameters, asserted), 2-stage training; '
                 'synthetic validation azimuth at chance for the whole run (clean MAE ~90 deg, Acc@10 ~5 %); diagnosis: the released 6M localises on the same synthetic set '
                 '(26.7 deg / 64.6 %; 4-8 mics 9.8-20.0 deg), SRP-PHAT recovers the labels (median 3.3 deg) -> optimisation failure, no pipeline bug; no v2, no tuning',
    training_run='yes: 103,433 steps x 512 = 53.0M snippets (Stage 1 99k steps, best clean-val checkpoint s1-084000 -> Stage 2 4,433 steps); 25,984 rooms / 51,968 RIRs',
    inference_run='yes: registered evaluation (RSL2019 dev complete population and test 80, LOCATA Task 1+2 and 3; RAW and GAIN) on CPU, installations A and B',
    steps_and_data_scale='103k of the paper\'s ~700k steps (~15 %); ~26k rooms vs 1.5M RIRs; ESC-50 instead of the unnamed Freesound subset; inverse-Sabine absorption instead of 13 materials',
    official_checkpoint='no (own weights; authors\' 1.5M checkpoint unreleased)', official_dataset='yes (evaluation: RSL2019, LOCATA)',
    evaluation_conditions='as 6M (registered 01:59 speech-frame rule, per-recording mean; RAW and GAIN separately)',
    paper_performance='Table 1 PhaseCoder-1.5M Small: RSL dev 22.12 / 28.03, RSL test 27.77 / 45.73, LOCATA 12.87 / 40.00',
    our_performance='RAW: RSL dev 96.84 / 3.10 (coverage 0.17 %), RSL test 100.00 / 0.00 (0.01 %), LOCATA undefined (0 % of speech frames get a direction); '
                    'GAIN: 100.76 / 5.31, 97.56 / 6.23, LOCATA 59.24 / 2.78 (8.4 %); A = B bitwise; best-of-37 on all speech frames 85-92 deg (chance)',
    deviations_from_official='independent re-implementation of the training data and recipe (paper Sec. 3.2; choices where the paper is silent registered 10:25); '
                             'reduced scale; coordinate-frame augmentation; XLA autotuning off; fresh AdamW moments in Stage 2 (registered fallback)',
    independent_verification='installations A and B bit-identical; independent re-scorer agrees to 9e-16; 6M through our construction bit-identical to the official eval_step',
    gpu_hours_this_run='3.77 (S lease)', peak_vram='1.60 GiB (training, cap 2.48 GiB); evaluation CPU, peak RSS 1.9 GB',
    latency='250 ms blocks', rtf='CPU RTF 0.005 (RSL) / 0.014 (LOCATA)', supported_speakers='one direction per frame',
    input_output_format='multichannel 16 kHz + microphone coordinates -> 38-way azimuth class per 250 ms (class 37 = no source)',
    rerun_command='bash recipes/phasecoder_1p5m_train_20261202.sh (with recipes/phasecoder_1p5m_retrain_20261202.py rirgen --workers 3 on cores 0-2); '
                  'bash recipes/phasecoder_1p5m_eval_20261202.sh; diagnosis: recipes/phasecoder_1p5m_diagnose_20261202.py synth|trainbatch (S lease)',
    resume_command='bash recipes/phasecoder_1p5m_train_20261202.sh (resumes from the last checkpoint; data stream is a function of the step)',
    remaining_components='a 1.5M model that localises: the paper\'s full ~700k-step schedule (~28 GPU-h at ~7 steps/s) or the authors\' checkpoint',
    limitations='do not read these numbers as PhaseCoder-1.5M performance: the registered model did not learn localization')
ROW_PHASECODER_LLM_SUBSTITUTE = dict(
    model='PhaseCoder', component='spatial audio LLM, SUBSTITUTE LLM (granite-speech-3.3-2b, NOT Gemma 3n), reduced-scale retrain',
    diff=lambda: pf('phasecoder_llm_20261202.csv', lambda r: r['component'].startswith('SUBSTITUTE spatial-audio LLM') and r['ours_A'] != ''
                    and r['paper_value'] != '', 'deg / m / % / WER'),
    implementation_status='IMPLEMENTATION COMPLETE at reduced scale (substitute system: trained and evaluated); paper numbers not reproduced',
    strict_status='n/a (substitute LLM, own projector/LoRA)', paper_faithful_status='no (substitute LLM, 18.5 % of the paper\'s steps)',
    previous_status='none (official system INCOMPLETE/BLOCKED)', result_origin=NEW,
    new_this_run='substitute system built from the paper (Sec. 3.3, App. C/D): frozen official PhaseCoder-6M -> 188 spatial tokens (160 ms hop) -> MLP projector (256->2048->2048) '
                 '-> BSA/ESA (reserved tokens) in the LLM input; LoRA r=8 on all 40 layers; Appendix D prompts verbatim; 5-stage curriculum; synthetic and RSL2019 spatial QA built before training; '
                 'baseline (released model, no spatial tokens) and SFT evaluated; scorers A (jiwer) and B (independent) agree to 2.8e-14',
    training_run='yes: 2,036 optimizer steps (370/278/278/555/555; paper 11,000), 16,288 example visits (paper 88,000), batch 1 x 8, lr 4e-5 linear decay per stage; '
                 'train-clean-100 5,400 scenes / 11,400 QA; val loss 7.01 -> 0.247',
    inference_run='yes: synthetic test (test-clean speakers, 512 per task) and RSL2019 QA (512 per task), baseline and SFT, greedy, batch 16',
    steps_and_data_scale='18.5 % of the paper\'s optimizer steps; 11,400 QA examples (paper <= 5,000 per task per stage, unshared scenes)',
    official_checkpoint='no: Gemma 3n gated (HTTP 403), projector/LoRA unreleased; substitute ibm-granite/granite-speech-3.3-2b @4ac2f02f (Apache-2.0) + official PhaseCoder-6M (frozen)',
    official_dataset='no (paper QA sets unreleased): own synthetic QA (LibriSpeech-PC, pyroomacoustics) and RSL2019 QA with DiCoW consensus transcripts',
    evaluation_conditions='paper v2 Table 3 cells: T1/T3 localization MAE (azimuth, elevation, distance; chronological slots), T2 accuracy, T3/T4 WER (mean/median), T4 accuracy (ours)',
    paper_performance='Gemma SFT synthetic: T1 4.75 / 3.15 / 0.75, T2 76.8 %, T3 WER 10.6, T4 WER 8.8; RSL2019: T1 11.9 / 8.7 / 1.28, T2 73.8 %',
    our_performance='SFT synthetic: T1 19.5 deg / 8.6 deg / 1.08 m, T2 55.3 %, T3 WER 14.3 (median 3.6), T3 MAE 13.8 / 7.2 / 1.07, T4 WER 73.7; '
                    'SFT RSL2019: T1 52.9 / 8.2 / 1.11, T2 48.1 %, T3 WER 57.0; baseline (no spatial tokens): azimuth 92-112 deg, T2 1.4-1.8 %, location coverage 0.4-3.6 %; '
                    'SFT coverage T1 98.1 % (synthetic) / 66.6 % (RSL), 0-speaker scenes all "none"',
    deviations_from_official='substitute LLM (Granite Speech 2B instead of Gemma 3n E4B); speech LoRA of Granite merged; reduced scale; own QA data and RSL references (DiCoW consensus, no Gemini/TIMIT); '
                             'GPU embeddings of the official encoder (differ from CPU in speech windows)',
    independent_verification='independent scorer B (own parser, normaliser, edit distance) equals scorer A (max |d| 2.8e-14); scorer self-test floor 2.49 deg / 2.56 deg / 0.135 m',
    gpu_hours_this_run='5.02 (training 2.35, evaluation 1.90, smoke + spatial-token extraction 0.59 on L; 0.17 on S)',
    peak_vram='training 6.62 GiB; evaluation 10.46 GiB allocated / 10.87 GiB reserved (cap 11 GiB)',
    latency='offline (30 s scene)', rtf='spatial tokens RTF 0.005; LLM stage batch 16 SFT 0.030 (test) / 0.086 (RSL), baseline 0.110 / 0.292; single stream 0.09-0.23',
    supported_speakers='up to 2 speakers per scene (paper tasks); 0-speaker scenes answered "none"',
    input_output_format='multichannel 16 kHz audio + microphone coordinates + mono mix + text prompt -> text answer (Appendix D field format)',
    rerun_command='cd .artifacts/outputs/phasecoder-llm-20261202 && bash scripts/run_train.sh; bash scripts/run_eval.sh sft:test baseline:test sft:rsl baseline:rsl; '
                  'cd scripts && for s in test rsl; do ../../../env/dixtral/bin/python -I -B pllm_score.py $s baseline sft && python3 -I -B pllm_score_independent.py $s baseline sft; done && python3 -I -B pllm_record.py '
                  '(snapshot: recipes/phasecoder_llm_20261202/)',
    resume_command='cd .artifacts/outputs/phasecoder-llm-20261202 && setsid nohup bash scripts/run_train.sh >> logs/train-driver.log 2>&1 < /dev/null & (continues from ckpt/resume.pt)',
    remaining_components='the official Gemma system (licence acceptance by the user; projector/LoRA/QA sets unreleased; 80 GB GPU for full scale); full-scale training of the substitute',
    limitations='never read as PhaseCoder\'s Gemma system; T4 accuracy is our definition; RSL WER uses noisy ASR-consensus references; RSL T1 often reports one of two sources (330 missed slots)')


ROWS = [
    dict(READY_UNCHANGED, model='pyannote Community-1', previous_status='C yes / B yes / A STRICT READY', diff=lambda: master('community'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (6 PASS; frozen, re-audited)',
         paper_faithful_status='yes (the Strict path is the paper-faithful path)',
         official_checkpoint='yes: pyannote/speaker-diarization-community-1 @3533c8cf',
         official_dataset='yes: AMI SDM/IHM, AISHELL-4, AliMeeting, VoxConverse v0.3, AVA-AVD (input definitions of AISHELL-4, AliMeeting, AVA-AVD registered post hoc)',
         evaluation_conditions='DER %, collar 0, overlap scored, full test sets',
         paper_performance='19.9 / 17.0 / 11.7 / 20.3 / 11.2 / 44.6',
         our_performance='19.909 / 17.049 / 11.691 / 20.321 / 11.143 / 44.611 (A = B)',
         deviations_from_official='none in code (pyannote-audio 4.0.0 a1ed3bb unmodified)',
         latency='offline (whole recording)', rtf='GPU RTF ~0.055', peak_vram='~3.2 GB',
         supported_speakers='unbounded (VBx clustering); 3 speakers / 2 simultaneous per 10 s window',
         input_output_format='mono 16 kHz WAV -> RTTM',
         rerun_command='python3 tools/reproduce.py community',
         independent_verification='independent re-audit VERIFIED; acceptance 0 approved-scope failures',
         limitations='RAMC withdrawn; MSDWild MISMATCH; Ego4D waits for the licence key'),
    dict(READY_UNCHANGED, model='DiariZen (s80-md, v2)', previous_status='C yes / B yes / A STRICT READY', diff=lambda: master('diarizen'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (10 PASS; frozen, re-audited)',
         paper_faithful_status='yes',
         official_checkpoint='yes: BUT-FIT/diarizen-wavlm-large-s80-md @6285693d, v2 @027b3e22',
         official_dataset='yes: AMI SDM, AliMeeting, NOTSOFAR-1 SC, MSDWild few.val, VoxConverse v0.3',
         evaluation_conditions='DER %, collar 0, overlap scored, 16 s window, 2- and 4-speaker-overlap checkpoints',
         paper_performance='AMI 14.0 / 13.9, AliMeeting 12.5 / 10.8, NOTSOFAR 17.9 / 16.7, MSDWild 15.6 / 15.8, VoxConverse 9.2 / 9.1',
         our_performance='13.987 / 13.921, 12.485 / 10.745, 17.888 / 16.728, 15.580 / 15.749, 9.187 / 9.162 (A = B)',
         deviations_from_official='torch 2.8 (release pin 2.1.1); segmentation batch 32; expandable_segments allocator',
         latency='offline (whole recording)', rtf='0.021-0.026', peak_vram='13.7-14.1 GB (GPU alone)',
         supported_speakers='unbounded (VBx); 2 (s80-md) / 4 (v2) per 16 s window',
         input_output_format='mono 16 kHz WAV -> RTTM',
         rerun_command='python3 recipes/ami.py <model> <corpus> <out> --resume',
         independent_verification='independent re-audit VERIFIED',
         limitations='NOTSOFAR reference and MSDWild UEM registered post hoc; AISHELL-4 and others outside the approved scope MISMATCH/BLOCKED'),
    dict(READY_UNCHANGED, model='Dixtral (Dixtral_QA)', previous_status='C yes / B yes / A STRICT READY', diff=lambda: master('dixtral'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (3 PASS; frozen, re-audited)',
         paper_faithful_status='yes',
         official_checkpoint='yes: BUT-FIT/Dixtral_QA @83d1ee56',
         official_dataset='yes: LibriSpeechMix 1/2/3 speakers (test-clean)',
         evaluation_conditions='cpWER %, oracle diarization, target-speaker transcription (Table 3)',
         paper_performance='2.2 / 3.1 / 5.6',
         our_performance='2.154 / 3.103 / 5.604 (A = B)',
         deviations_from_official='one process instead of the 8-process torchrun',
         latency='offline', rtf='0.047-0.082', peak_vram='>= 10 GB',
         supported_speakers='validated up to 3 (model limit unpublished)',
         input_output_format='mono 16 kHz + oracle diarization -> per-speaker transcripts',
         rerun_command='python3 -u tools/run_dixtral_asr.py --pinned-runtime lsmix-1 lsmix-2 lsmix-3',
         independent_verification='independent re-audit VERIFIED',
         limitations='always needs oracle diarization; NOTSOFAR and AMI rows MISMATCH'),
    dict(READY_UNCHANGED, model='DiCoW v3.3', previous_status='C yes / B yes / A STRICT READY', diff=lambda: master('dicow'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (8 approved, 16 PASS in total; frozen, re-audited)',
         paper_faithful_status='yes',
         official_checkpoint='yes: BUT-FIT/DiCoW_v3_3 @c34b64d9',
         official_dataset='yes: AMI SDM / IHM-mix, LibriSpeechMix 1-3, Libri2Mix, Libri3Mix',
         evaluation_conditions='tcpWER %, collar 5 s, oracle and DiariZen segmentations',
         paper_performance='AMI SDM 14.5 (oracle) / 18.6 (DiariZen), IHM-mix 11.0 / 15.2, LSMix, Libri2Mix, Libri3Mix (16 cells)',
         our_performance='AMI SDM 14.430 / 18.581, IHM-mix 10.983 / 15.256, ... (A = B; all 16 in master_evaluation.csv)',
         deviations_from_official='one process instead of 8',
         latency='offline, 30 s windows', rtf='0.108-0.151', peak_vram='13.4-15.4 GB',
         supported_speakers='follows the diarization input (one target speaker per request)',
         input_output_format='mono 16 kHz + diarization mask -> time-stamped transcripts',
         rerun_command='python3 -u tools/dicow_official_full.py dicow-<split>-<...> --installation a',
         independent_verification='independent re-audit VERIFIED',
         limitations='AMI SDM DiariZen PASS uses the paper value 18.6 (the card says 18.7, outside 0.10); weak on fully overlapped 2+ speakers'),
    dict(model='NVIDIA Nemotron-3-Diarization', component='full system (streaming diarizer)',
         diff=lambda: pf('nemotron_20261202.csv', lambda r: r['metric'] == 'DER_percent' and r['ours_A'] != ''
                         and r['paper_value'] != '' and 'spk' not in r['paper_condition'], 'DER points'),
         implementation_status='IMPLEMENTATION COMPLETE (all 24 zero-cost card conditions, both stacks)',
         strict_status='not READY (no Strict round: admitting the 16 GB patch needs a verdict-code change that voids the 4 READY re-audit bindings, '
                       'and at most 4/8 approved-scope conditions would pass on DER+SCA; criteria unchanged; 4 Track B MISMATCH rows unchanged)',
         paper_faithful_status='yes (NOTSOFAR-1 card command literal; AMI/AliMeeting via the 16 GB patch, now shown bitwise equal to the UNMODIFIED default path on every pair compared)',
         previous_status='C yes / B yes / A not READY',
         result_origin=REUSED + '; new evidence: patch-vs-default equivalence and joint DER+SCA counts',
         new_this_run='patch vs UNMODIFIED card default path: 12/12 pairs EQUIVALENT (features valid+padded bitwise, posteriors and RTTMs identical, NeMo DER/SCA/MAE bitwise; '
                      'a spy shows the patch ran: torch.stft 0 calls, lean featurizer bound); code diff classified (device placement / lifetime; torch.stft -> same ATen primitives; '
                      '|X|^2 row by row); joint DER+SCA inside tolerance A 14/24, B 15/24, both 12/24; mismatch causes: CUDA/PyTorch stack (AMI SDM 1.04/0.64/0.32 DER, '
                      'NOTSOFAR-1 SC) and input definitions (AliMeeting Near count, NOTSOFAR-1 MHM counts: local headset mix makes only even totals reachable)',
         training_run='no', inference_run='yes: 24 equivalence runs (official checkpoint; NOTSOFAR-1 SC whole set 30.4/1.04 s, AMI/AliMeeting last card sub-batches, AMI 3000 route) in cu13 and cu12; no performance value replaced',
         steps_and_data_scale='n/a (official checkpoint); full official test sets',
         official_checkpoint='yes: nvidia/Nemotron-3-Diarization @52a43267 (.nemo 867c53f5...), NeMo 9b3fd80 e2e_diarize_speech.py',
         official_dataset='yes: AMI Test SDM/MHM, AliMeeting Test Far, NOTSOFAR-1 SC; own headset sums for AliMeeting Near and NOTSOFAR-1 MHM (official mix unpublished); DIHARD III / CALLHOME paid',
         evaluation_conditions='DER % collar 0 (card scorer), SCA % and speaker-count MAE, 4 latencies 30.4 / 1.04 / 0.64 / 0.32 s, bf16, batch 32',
         paper_performance='e.g. AMI SDM 11.14 / 12.80 / 13.06 / 12.95; NOTSOFAR-1 MHM 6.77 / 7.70 / 7.99 / 8.65',
         our_performance='AMI SDM A 11.110 / 12.815 / 13.176 / 13.392 (B 11.128 / 12.697 / 13.080 / 13.089); NOTSOFAR-1 MHM A 6.757 / 7.790 / 8.027 / 8.575; '
                         'DER within 0.10 in both stacks for 19/24 conditions; joint DER+SCA within tolerance A 14/24, B 15/24, both 12/24',
         deviations_from_official='16 GB tensor-lifetime patch (tools/nemotron_lean_frontend.py; bitwise equal to the unmodified default path where compared) or the equal max_batch_dur=3000 route; '
                                  'AliMeeting Far channel 0; own headset sums; explicit default arguments; expandable_segments; RTX 5080 vs card RTX PRO 5000',
         independent_verification='two official stacks (cu13 A, cu12 B); default-vs-patch 12/12 bitwise (this directive); feature-level checks bitwise on all 10 stack x channel pairs; 31/32 end-to-end runs bitwise equal to the stored runs',
         gpu_hours_this_run='0.36 (21.8 GPU-min, EXCLUSIVE lease 10:14-10:49)',
         peak_vram='unmodified NOTSOFAR-1 card path 9.06 GiB, patch <= 6.09 GiB (this directive); card batching on AMI/AliMeeting 13.84-13.89 GiB (patched); single stream ~1.5 GiB',
         latency='streaming; input buffer latency 30.4 / 1.04 / 0.64 / 0.32 s; step 9-12 ms (single stream)',
         rtf='RTFx batch 1 eager 303 / 52 / 39 / 24 (A); batch 32 eager 6780 / 422 / 285 / 144 (A)',
         supported_speakers='up to 8 (8 fixed output tracks, multi-label); validated AMI 4, AliMeeting up to 4, NOTSOFAR-1 3-7',
         input_output_format='mono 16 kHz WAV manifest -> [T, 8] speaker probabilities (10 ms) + RTTM',
         rerun_command='bash recipes/nemotron_paperfaithful_20261202_gpu.sh; python3 tools/nemotron_paperfaithful_summary_20261202.py; '
                       'equivalence: bash recipes/nemotron_equivalence_20261202_gpu.sh; python3 tools/nemotron_equivalence_diff_20261202.py; python3 tools/nemotron_equivalence_record_20261202.py',
         resume_command='same (each run writes its own folder; finished pairs are skipped)',
         remaining_components='first card sub-batch of AMI ([0,12)) and AliMeeting ([0,17)) has no unmodified-default reference in cu13 (needs ~21 GiB); DIHARD III / CALLHOME (paid LDC); compiled-mode RTFx',
         limitations='AMI SDM low-latency and NOTSOFAR-1 SC rows outside 0.10 in one stack; SCA differs in 9/24; Strict would need a new criterion and verdict-code change (user decision)'),
    dict(model='LS-EEND (AMI checkpoint)', component='full system (online EEND)',
         diff=lambda: pf('lseend_20261202.csv', lambda r: 'max_speakers 5' in r['component'] and 'raw' in r['paper_condition'],
                         'DER points'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='MISMATCH (criteria unchanged)',
         paper_faithful_status='yes (registered 01:59: sox -R lineage resampling, max_speakers 5 by the paper rule)',
         previous_status='C yes / B yes / A MISMATCH',
         result_origin=REUSED + '; new: residual-gap analysis with two registered diagnostics (diagnostics never replace the result)',
         new_this_run='13 hypotheses tested (SoX 14.4.1 / 14.4.2 / Ubuntu builds, Kaldi s5c chain, PCM, reco2dur and boundaries, 10 ms grid, librosa 0.9.2 vs 0.10.2, '
                      'BUT reference history, pyannote metric versions, checkpoint hyper-parameters, MS/FA/SC decomposition); diagnostics D2 pipe reader eval 20.992 / dev 21.452, '
                      'D1 SoX 14.4.1 eval 21.065 / dev 21.429; no officially grounded error, nothing fixed or re-run; excess lies in speaker assignment (oracle-SAD gap +0.65 / +1.10 > raw gap), IB4002 = 16 % of dev error',
         training_run='no', inference_run='yes (CPU only): diagnostics D1 and D2 on eval 16 + dev 18 meetings; 100 ms preliminary_DER not used',
         steps_and_data_scale='n/a (released ami.ckpt); full AMI Mix-Headset eval/dev',
         official_checkpoint='yes: released ami.ckpt (5b1df8f0...); not shown to be the Table VII model',
         official_dataset='yes: AMI Mix-Headset eval 16 / dev 18 meetings; BUT only_words RTTMs (authors\' files unpublished)',
         evaluation_conditions='DER %, official metrics.py at 10 ms, collar 0, overlap scored, threshold 0.5, median 1; raw and oracle SAD',
         paper_performance='eval 20.76 / dev 20.97 (oracle SAD 16.66 / 16.74)',
         our_performance='eval 20.993 / dev 21.451 (oracle SAD 17.306 / 17.837); MS/FA/SC eval 11.48/3.81/5.69, dev 9.70/4.98/6.77; '
                         'official config S=4: 21.130 / 21.287; S=8: 20.562 / 21.984 (A = B byte-identical)',
         deviations_from_official='decoder key rename (as streaming_infer_dia.py:128-129); oracle-SAD patch; metrics.py via gen_ref; '
                                  '8 kHz conversion from the code lineage; BUT reference; CPU 1 thread; max_speakers 5 vs YAML 4',
         independent_verification='installations A and B byte-identical (PCM, predictions, DER components); dither diagnostic (3 draws); SoX source builds reproduce our PCM 34/34',
         gpu_hours_this_run='0 (CPU; 148 MB disk)', peak_vram='none (CPU); peak RSS 4.7-7.3 GiB',
         latency='frame-online model (~0.97 s look-ahead); scored offline', rtf='CPU 1 thread 0.015-0.025',
         supported_speakers='max_speakers 5 at test (4 in the release YAML; AMI checkpoint)',
         input_output_format='mono 8 kHz PCM16 (converted from 16 kHz) -> frame posteriors -> RTTM / DER',
         rerun_command='bash recipes/lseend_paperfaithful_20261202.sh; lseend_paperfaithful_20261202.py collect; lseend_paperfaithful_20261202_record.py; '
                       'gap analysis: bash recipes/lseend_gap_20261202.sh; bash recipes/lseend_gap_20261202_d2.sh; .artifacts/env/lseend/bin/python -I recipes/lseend_gap_20261202_record.py',
         resume_command='same (finished meeting outputs are kept)',
         remaining_components='residual +0.233 / +0.481 attributed to undisclosed items (authors\' 8 kHz files: SoX family and dither draw; Table VII checkpoint identity; max_speakers conflict; GPU arithmetic)',
         limitations='CALLHOME, DIHARD II/III and simulated sets need paid LDC data; ablation checkpoints unreleased; dev unstable under dither (ES2011d 29-47 %)'),
    dict(model='SPATEX', component='variable-array model (released spatex_variable.pt, epoch 85)',
         diff=lambda: pf('spatex_official_20261202.csv', lambda r: True, 'metric units', paper='paper', ours='A'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='not READY (master_evaluation.csv unchanged: 42 SPATEX rows BLOCKED_ASSET, Strict not re-run; on the released data all 19 registered-tolerance cells are inside, but 12 cells (dIPD/dITD/dILD/PESQ/Pres@5) have no registered Strict tolerance, so their conditions cannot pass under unchanged criteria; 2026-12-01 decision kept)',
         paper_faithful_status='yes; separate PAPER-FAITHFUL tolerance protocol (registered 10:28 after the results were known, disclosed as post hoc): 30/31 cells inside, '
                               '7/8 conditions PASS (4ch fixed and 2-8 matched only through judgment-dependent dITD tolerances 0.544 / 1.146), 9-10 unmatched NOT PASS (dITD |d| 0.464 vs T 0.166)',
         previous_status='C yes / B yes / A not READY',
         result_origin=REUSED + ' (3,500-scene A/B runs not repeated); new: cell audit, PF tolerance protocol, dITD analysis',
         new_this_run='31-cell audit: 19 toleranced cells inside the Strict tolerance (max |d| 0.020 dB); other 12: PESQ <= 0.0035, dIPD <= 0.0038, dILD <= 0.0005, Pres@5 <= 0.4 pp, dITD 0.27-0.46; '
                      'dITD analysis: FFT library, precision of the metric, tie rule (0 exact ties), interpolation and aggregation excluded; whole-lag flips between near-equal GCC-PHAT peaks; '
                      'GPU fp32 batch 1 equals the authors on 500/500 1_4ch_fixed scenes, the release-default AMP batch 8 differs on 13; nothing changed (no setting chosen by agreement with the paper); '
                      'audit findings SPX-M3 resolved, SPX-M4 resolved for the PF track, SPX-M1 partly, SPX-M2 unchanged for Strict',
         training_run='no',
         inference_run='no new result inference; dITD diagnostic only: GPU fp32 batch 1 on 1_4ch_fixed (500 scenes) and 3_var_match (290 scenes) in one 10-min S lease',
         steps_and_data_scale='n/a (released checkpoint); 7 released test sets, 3,500 scenes',
         official_checkpoint='yes: spatex_variable.pt epoch 85 (99d87335...)',
         official_dataset='yes: Heiheihaha17/SPATEX-testsets @e644e84, 7 sets, 3,500 scenes',
         evaluation_conditions='run_testsets --paper_metrics and eval_doa_preservation (offset 0; +-5/10/15 deg); 9-10 mic sets with loader budget 9/10',
         paper_performance='Table 1-3, Figure 2 (31 variable-array cells): e.g. 4ch 12.9, 2-8 matched 14.23, 9-10 unmatched 15.98 SI-SNRi',
         our_performance='12.898 / 14.231 / 15.970 SI-SNRi; all 19 toleranced values inside 0.10 (A = B byte-identical); PESQ 3.4116 / 3.6465; dITD 5.292 / 6.269 / 7.354 (paper 5.00 / 6.00 / 6.89)',
         deviations_from_official='9/10-mic loader budget (no official command); soundfile backend for 9-channel WAVs; n_workers 0; torch 2.8',
         independent_verification='CPU torch 2.4.1 pact.infer + own numpy SI-SNR on 175 scenes (|d| mean 0.008-0.020 dB); per-scene match with the authors\' exports; dITD recomputed with numpy/scipy/torch (0 lag changes)',
         gpu_hours_this_run='0.17 (dITD diagnostic, S lease, peak 1.19 GiB)',
         peak_vram='~12.4 GB (run_testsets batch 8), 4-5 GB (DOA runs)',
         latency='offline (whole 2 s scene)', rtf='GPU RTF 0.04-0.16 (earlier measurement)',
         supported_speakers='one target per call (trained with 1 target + 2 interferers); 2-10 microphones evaluated',
         input_output_format='multichannel 8 kHz WAV + microphone coordinates + oracle target DOA -> multichannel target estimate',
         rerun_command='bash recipes/spatex_official_20261202_labels.sh; bash recipes/spatex_official_20261202_gpu.sh; python3 recipes/spatex_official_20261202_collect.py; '
                       'python3 -I recipes/spatex_paperfaithful_20261202.py; dITD: bash recipes/spatex_ditd_gpu_20261202.sh; python3 recipes/spatex_ditd_20261202_evidence.py',
         resume_command='same (finished subsets are skipped)',
         remaining_components='Strict adoption of the PF protocol or of dITD tolerances is a user decision; 9-10 unmatched dITD',
         limitations='dITD +0.27..+0.46 from whole-lag GCC-PHAT flips of near-equal peaks (execution numerics); PF tolerances for dITD set after the results were known'),
    dict(model='SPATEX', component='fixed-4 model, authors\' checkpoint (Table 3 fixed-4 row, Figure 2 fixed curves; 11 cells)', diff=None,
         absolute_difference='not measurable', relative_difference='',
         implementation_status='BLOCKED (asset)', strict_status='BLOCKED (asset)', paper_faithful_status='BLOCKED (asset)',
         previous_status='BLOCKED (checkpoint 97.pt unreleased); retraining HARDWARE-BLOCKED (OOM on 16 GB)',
         result_origin='n/a', new_this_run='final asset search: no fixed-array checkpoint in any official channel',
         training_run='no', inference_run='no', steps_and_data_scale='n/a',
         official_checkpoint='no: 97.pt unreleased', official_dataset='yes (1_4ch_fixed released)',
         evaluation_conditions='as the variable-array row', paper_performance='Table 3 fixed-4 row and Figure 2 fixed-array curve (11 cells)',
         our_performance='none (no checkpoint)', deviations_from_official='n/a', independent_verification='n/a', gpu_hours_this_run='0',
         peak_vram='n/a', latency='offline', rtf='n/a', supported_speakers='one target per call, 4 fixed microphones',
         input_output_format='4-channel 8 kHz WAV + oracle DOA -> 4-channel estimate', rerun_command='n/a', resume_command='n/a',
         remaining_components='authors\' fixed-4 checkpoint (97.pt)', limitations='never substitute the variable-array model or our retrain for this row'),
    ROW_SPATEX_FIXED4_RETRAIN,
    dict(model='PhaseCoder', component='6M encoder (released checkpoint)',
         diff=lambda: pf('phasecoder_20261202.csv', lambda r: r['track'] == 'PAPER_FAITHFUL_RAW' and r['model'] == 'PhaseCoder'
                         and r['component'] == '6M encoder' and r['ours_A'] != '', 'deg / %'),
         implementation_status='COMPONENT COMPLETE',
         strict_status='BLOCKED (7 conditions; evaluation lists, speech-frame rule unpublished)',
         paper_faithful_status='RAW yes; GAIN no (research condition)',
         previous_status='C yes (component) / B RAW yes / A BLOCKED',
         result_origin=REUSED,
         new_this_run='used frozen as the spatial encoder of the substitute LLM (GPU); verified that every evaluation uses the pristine tree src/phasecoder-pristine-7db2e47c '
                      '(the working copy src/phasecoder carries a local jnp.tile edit that moves posteriors by up to 0.67; never used); CPU vs GPU encoder outputs differ in speech windows (argmax agreement azimuth 95.5 %)',
         training_run='no', inference_run='no new paper-faithful inference (A/B reused)',
         steps_and_data_scale='n/a (released checkpoint)',
         official_checkpoint='yes: google-deepmind/phasecoder 7db2e47c',
         official_dataset='yes: LOCATA Task 1/2/3 (all public, Task 2 = 15 vs paper 14), RSL2019 dev (25,920) / test (80)',
         evaluation_conditions='MAE deg / Acc@10 % on speech frames with a direction, per-recording mean; RAW and frozen causal GAIN separately',
         paper_performance='RSL dev 4.33 / 95.54, RSL test 11.63 / 82.31, LOCATA 7.44 / 86.96, Task 3 9.85',
         our_performance='RAW 4.61 / 97.99, 10.26 / 83.38, 3.82 / 92.59 (recall 12.2 %), 5.67; GAIN 4.61 / 98.05, 12.44 / 80.79, 5.87 / 87.04, 6.67 (A = B bitwise)',
         deviations_from_official='registered speech-frame rule and averaging (unpublished); full public populations; grid origin -180 deg; RSL axes; GAIN is a research addition',
         independent_verification='installations A and B bit-identical on 245,299 frames; scorer equals the reviewed frame metric on LOCATA',
         gpu_hours_this_run='0 (paper-faithful track); GPU embedding for the LLM is counted in the LLM row',
         peak_vram='none (CPU)', latency='250 ms blocks (causal gain uses the past only)', rtf='CPU, 13-29 ms per 250 ms frame (earlier measurement)',
         supported_speakers='one direction per frame', input_output_format='multichannel 16 kHz + microphone coordinates -> 38-way azimuth class per 250 ms (class 37 = no source)',
         rerun_command='bash recipes/phasecoder_paperfaithful_fetch_20261202.sh; recipes/phasecoder_paperfaithful_20261202.py infer-locata|infer-rsl --label A|B, score, params; recipes/phasecoder_paperfaithful_record_20261202.py',
         resume_command='same', remaining_components='speech-frame rule and evaluation lists (unpublished) for Strict',
         limitations='RAW localizes only 12.2 % of LOCATA speech frames'),
    dict(model='PhaseCoder', component='1.5M encoder, authors\' checkpoint', diff=None, absolute_difference='not measurable', relative_difference='',
         implementation_status='BLOCKED (asset)', strict_status='BLOCKED (asset)', paper_faithful_status='BLOCKED (asset)',
         previous_status='INCOMPLETE (checkpoint unpublished)', result_origin='n/a',
         new_this_run='final official-asset search (repository, releases, model cards, paper versions): no 1.5M checkpoint -> independent retrain row',
         training_run='no', inference_run='no', steps_and_data_scale='n/a', official_checkpoint='no (unreleased)', official_dataset='yes (same evaluation sets as 6M)',
         evaluation_conditions='as 6M', paper_performance='Table 1 PhaseCoder-1.5M Small: RSL dev 22.12 / 28.03, RSL test 27.77 / 45.73, LOCATA 12.87 / 40.00',
         our_performance='none', deviations_from_official='n/a', independent_verification='n/a', gpu_hours_this_run='0', peak_vram='n/a',
         latency='250 ms blocks', rtf='n/a', supported_speakers='one direction per frame', input_output_format='as 6M', rerun_command='n/a', resume_command='n/a',
         remaining_components='authors\' 1.5M checkpoint', limitations='never substitute the retrain for this row'),
    ROW_PHASECODER_1P5M_RETRAIN,
    dict(model='PhaseCoder', component='spatial audio LLM, official system (Gemma 3n + projector + LoRA)', diff=None, absolute_difference='not measurable', relative_difference='',
         implementation_status='BLOCKED (licence / asset)', strict_status='BLOCKED', paper_faithful_status='BLOCKED',
         previous_status='INCOMPLETE (Gemma gated; projector, LoRA unreleased)', result_origin='n/a',
         new_this_run='access re-checked 10:02 KST: google/gemma-3n-E4B-it, gemma-3n-E2B-it and gemma-3-4b-it config.json HTTP 403 with the user\'s token (licence not accepted; '
                      'the same token reads pyannote gated repos = 200); not bypassed (no mirror, no other account); projector, LoRA, BSA/ESA ids and QA sets unreleased',
         training_run='no', inference_run='no', steps_and_data_scale='n/a', official_checkpoint='no (Gemma licence not accepted; projector/LoRA unreleased)',
         official_dataset='no (spatial QA sets unreleased)', evaluation_conditions='paper v2 Table 3 (Synthetic and RSL2019 x Tasks 1-4)',
         paper_performance='v2 Table 3', our_performance='none', deviations_from_official='n/a', independent_verification='n/a', gpu_hours_this_run='0', peak_vram='n/a',
         latency='n/a', rtf='n/a', supported_speakers='up to 2 speakers per scene (paper tasks)', input_output_format='multichannel audio -> text (JSON-like answers)',
         rerun_command='n/a', resume_command='n/a',
         remaining_components='user must accept the Gemma licence on Hugging Face; projector/LoRA weights and QA sets from the authors', limitations='paper system needs an 80 GB GPU for training'),
    ROW_PHASECODER_LLM_SUBSTITUTE,
]


# Master directive (2026-12-02 18:49) section 14: five separate states. Keyed by (model, start of component).
FIVE = [
    (('pyannote Community-1', 'DiariZen (s80-md, v2)', 'Dixtral (Dixtral_QA)', 'DiCoW v3.3'), '', '5 STRICT OFFICIAL REPRODUCTION (approved scope); also 4 PAPER-FAITHFUL and 3 IMPLEMENTATION COMPLETE',
     'n/a (official checkpoint)', 'n/a'),
    (('NVIDIA Nemotron-3-Diarization',), '', '4 PAPER-FAITHFUL REPRODUCTION (not 5: Strict not READY)', 'n/a (official checkpoint)', 'n/a'),
    (('LS-EEND (AMI checkpoint)',), '', '4 PAPER-FAITHFUL REPRODUCTION (not 5: Strict MISMATCH)', 'n/a (official checkpoint)', 'n/a'),
    (('SPATEX',), 'variable-array', '4 PAPER-FAITHFUL REPRODUCTION (not 5: Strict not READY)', 'n/a (official checkpoint)', 'n/a'),
    (('SPATEX',), "fixed-4 model, authors'", 'BLOCKED (authors\' 97.pt unreleased)', 'n/a', 'n/a'),
    (('SPATEX',), 'fixed-4 model, INDEPENDENT', '1 ARCHITECTURE IMPLEMENTED (training path proven equal to the official one; NOT TRAINING VALIDATED)',
     'Gate 2b PASS (overlay == unpatched over two optimizer steps, bitwise); Gate 3 tiny-set NOT PASS after 1,896 steps (train SI-SNRi +9.11 dB, '
     'DOA switch 3/16 vs released 85.pt 15/16); Gate 4 not run (disk)',
     '125,000 steps / 1,000,000 scenes: ~226 GPU-h (~9.4 days) at 1.28 scenes/s alone on the RTX 5080; 5.6 GB checkpoints'),
    (('PhaseCoder',), '6M', '4 PAPER-FAITHFUL REPRODUCTION for RAW (component); GAIN is a research condition', 'n/a (official checkpoint)', 'n/a'),
    (('PhaseCoder',), "1.5M encoder, authors'", 'BLOCKED (authors\' checkpoint unreleased)', 'n/a', 'n/a'),
    (('PhaseCoder',), '1.5M encoder, INDEPENDENT', '1 ARCHITECTURE IMPLEMENTED (NOT TRAINING VALIDATED: v1 at chance)',
     'Gate 1 PASS, Gate 2 PASS; Gate 3 learns ONE fixed geometry (held-out Acc@10 40-95 % over seeds at 8k steps) but stays at chance on random '
     'geometries across the initial arms. Gate 3e (12k updates per arm): fresh utterance Acc@10 on seen/novel geometries (%) '
     'circle tile 83.59/7.23, circle repeat 86.33/4.49, random K1 repeat 97.27/5.66, K2 repeat 24.61/6.84. '
     'Cross-array failure reproduced; underlying cause open. evidence/inputs/phasecoder-1p5m-gates-20261202/gate3e.json',
     'paper ~700k steps: ~28 GPU-h at ~7 steps/s; registered reduced Gate 5: ~3.8 GPU-h'),
    (('PhaseCoder',), 'spatial audio LLM, official', '1 ARCHITECTURE IMPLEMENTED on a random tiny Gemma3n only (official weights BLOCKED: licence 403)',
     'tiny random Gemma3n: shapes, masks, gradients only on LoRA + projector, spatial tokens change logits (no real training possible without weights)',
     'E4B reduced (0.185 x): ~5.1 GPU-h; paper scale ~28 GPU-h; evaluation ~2.8 GPU-h; needs the EXCLUSIVE lease (~11.4 GiB with per-layer embeddings on CPU) and 15.7 GB disk'),
    (('PhaseCoder',), 'spatial audio LLM, SUBSTITUTE', 'trained reference experiment, NOT IMPLEMENTATION COMPLETE (does not use spatial information for T2/T4)',
     'controls: T1 azimuth 19.7 deg -> 88.3 (zeroed) / 85.0 (shuffled), answers move with a +90 deg rotation; T2 51-58 % and T4 unchanged under every control',
     'paper scale (11,000 steps): ~13 GPU-h at the measured rate (2,036 steps = 2.35 h)'),
]


def five(row):
    for models, prefix, level, tv, est in FIVE:
        if row['model'] in models and row['component'].startswith(prefix):
            return level, tv, est
    raise AssertionError(row['model'] + ' / ' + row['component'])


def update_december_3(row):
    """Add verified follow-up evidence without changing a condition verdict."""
    model, component = row['model'], row['component']
    notes = {
        'pyannote Community-1': 'MSDWild: all 490 recordings identical across A/B. Complete DER 23.41619%; endpoint UEM 23.33100%; equal-recording macro DER 28.41063%.',
        'DiariZen (s80-md, v2)': 'Same 48 seconds of AISHELL-4: 2.1.1 CPU vs 2.8 CPU, max posterior delta 0.0000668, 84 identical embeddings and identical final RTTM. Both used batch 4. At release batch 32, both activity/embedding tensors and all 13 RTTM turns also matched. On the entire 2,226.67 s L_R004S02C01 meeting, the 2.1.1 CPU batch-32 output matched both archived 2.8 CUDA RTTMs byte-for-byte (DER 12.60194%). Paired 2.1.1/2.8 CPU batch 32 agreed on all 1,383 chunks for powerset argmax, embeddings, active assignments and final RTTM; 107 raw assignments differed before masking.',
        'Dixtral (Dixtral_QA)': 'Reconstructed oracle masks and checked transcript scoring on 7,860 LibriSpeechMix recordings. cpWER 2.15378/3.10264/5.60409%. AMI/NSF cpWER 19.6851/25.6773%, 1,181 masks unchanged after supervision reordering. QA and summary remain separate.',
        'DiCoW v3.3': 'Direct release-manifest evaluation entry verified for NSF Small-SDM and Libri3Mix both. Whole-split independent A/B Libri3Mix both tcpWER: oracle 27.701354%, DiariZen 38.583833% (3,000 sessions each). Preserved as independently verified outside the frozen Strict count by user decision. Registered paper 18.6 and card 18.7 for AMI SDM DiariZen retained separately.',
        'NVIDIA Nemotron-3-Diarization': 'Re-scored 48 saved runs. AMI SDM 0.32 s DER 13.3918/13.0887 versus 12.95. TS3003c full singleton FP32 CPU native/lean 10,709 streaming updates, all final posteriors and RTTM identical, DER 8.710604%, speaker count 4/4. Default first AMI and AliMeeting literal CUDA batches remain unverified.',
        'LS-EEND (AMI checkpoint)': 'Re-scored all 34 meetings. IB4002 contributes 16.204% of observed dev errors and 4.943% of reference time. Whole dev layerwise probe first met the two-stage separation criterion at Conformer block 3; independently reproduced. On the IB4001/IB4002 pair the first within-block crossing occurs at the block 3 convolution residual. Contribution to the paper difference is unknown.',
    }
    note = notes.get(model)
    inputs = base / 'evidence/inputs'
    if component.startswith('1.5M encoder, INDEPENDENT'):
        note = ('Nested rotated circles K=1/2/4/8/16: seen-bank Acc@10 86.33/62.89/6.25/5.47/5.86%. '
                'K1-to-K2 curriculum 61.72%, novel arrays 6.45%. At matched expected per-array exposure, known/novel Acc@10 was 88.67/4.49% (K2, 24k) and 90.23/5.08% (K4, 48k). Frozen v1 tracked a consistent 90-degree turn in 1/111 common emissions.')
        row['training_validation'] += ' ' + note
        row['remaining_components'] = 'Multi-array optimization/held-out transfer, registered Gate 4 and Gate 5, then full training and paper evaluation.'
    elif component.startswith('6M encoder'):
        note = ('RAW LOCATA Tasks 1+2 conditional Acc@10 92.59%, all eligible speech frames 11.19%. '
                'Independent synthetic 90-degree rotation followed in 139/140 common emissions. Paper frame selection unresolved.')
    elif component.startswith('fixed-4 model, INDEPENDENT'):
        note = ('Eight CPU FP32 and eight GPU AMP optimizer steps per path, 16 microbatches each, 749 model tensors and 2,211 Adam tensors bitwise identical. '
                'Hold-2 unseen target switches 4/16 vs 14/16 for released 85.pt, SI-SNRi -4.70 vs +11.09 dB. '
                '12-step paired versus standard supervision: known joint handoffs 4/4 versus 1/4; speaker-disjoint 0/4 versus 1/4. '
                'CUDA FP16 break/restart including non-boundary replay and GradScaler matched continuous training. Hold3 chose the louder of two sources on all 8 cue-level conflicts across four speaker-disjoint 256 ms crops. '
                'On 12 disjoint full two-second scenes, the requested quieter source beat the competing source in 0/24 conflict trials for hold3 and 21/24 for released 85.pt. Independent scoring verified all 256 forwards.')
        row['implementation_status'] = 'Stage 1, reduced-scale retrain and partial evaluation; direction-conditioned learning unvalidated.'
        row['training_validation'] = note
        hold = inputs / 'spatex-fixed4-hold3-20261203.json'
        if hold.exists():
            d = json.loads(hold.read_text())
            final = d['curve'][-1]
            switches = round(final['switch']['frac_closer_to_int1_than_target'] * d['n_scenes'])
            row['training_validation'] += (f" Hold 3 ended at {d['optimizer_steps']} steps, SI-SNRi "
                f"{final['eval']['si_snri']:.2f} dB and {switches}/{d['n_scenes']} switched.")
        comparison = inputs / 'spatex-fixed4-benchmark-ab-20261203.json'
        if comparison.exists():
            d = json.loads(comparison.read_text())
            reduced = json.loads((inputs / 'spatex-fixed4-retrain-20261202.json').read_text())['evaluation']
            b_cells = sum(c['paper_table'] == 'Figure 2' and c['ours_B'] != '' for c in reduced['paper_cells'])
            row['inference_run'] = f'500-scene Table 3, A and B; Figure 2 A 8/8, B {b_cells}/8 cells.'
            row['independent_verification'] = (f"500 scenes in A/B; max absolute row differences {d['per_scene_max_absolute_difference']}. "
                                               'Source evidence/inputs/spatex-fixed4-benchmark-ab-20261203.json.')
        row['remaining_components'] = 'Target switching, held-out validation, full-scale training and A/B evaluation. Author 97.pt unavailable.'
    elif component.startswith('variable-array'):
        note = 'Reaggregated 31 cells. The 9–10-mic unmatched dITD is 7.35417 vs 6.89 microseconds; 19 registered cells pass and 30/31 post-hoc cells pass.'
    elif component.startswith('spatial audio LLM, official'):
        note = 'Authenticated metadata accessible; pinned c1221e9c config.json HTTP 403, GatedRepo. No local E4B weights.'
        row['evaluation_conditions'] = 'Synthetic and RSL2019, T1–T4. The 24 spatial SFT metrics and 24 untuned control metrics are listed in research_baseline/paper_faithful/GEMMA_TABLE3_20261203.csv, outside the historical encoder-only IDs.'
        row['official_checkpoint'] = 'Google E4B is gated. Local account could read metadata but received GatedRepo 403 for the pinned config. Author projector and LoRA unavailable.'
        row['limitations'] = 'Real E4B throughput and VRAM unmeasured. The estimated 11.44 GiB with CPU per-layer embeddings requires a real-weight check. Paper task rosters and adapters remain unavailable.'
        row['rerun_command'] = 'bash recipes/phasecoder_llm_20261202/gemma_when_licensed.sh check'

    if component.startswith('1.5M encoder, INDEPENDENT'):
        note += (' Continuous rotation at 48,000 updates: circle and arbitrary each 39/512 within 10 degrees, '
                 'MAE 85.71 degrees. Fixed 128 contexts x 22 paired geometry arms predicted +50 degrees throughout.')

    if note:
        row['new_this_run'] = note
        row['result_origin'] = 'Frozen status and historical benchmark scores plus follow-up evidence 2026-12-03 KST.'


def add_checkpoint_sizes(row):
    model, component = row['model'], row['component']
    keys = {
        'pyannote Community-1': ['community'], 'DiariZen (s80-md, v2)': ['diarizen', 'diarizen-v2'],
        'Dixtral (Dixtral_QA)': ['dixtral'], 'DiCoW v3.3': ['dicow'],
        'NVIDIA Nemotron-3-Diarization': ['nemotron'], 'LS-EEND (AMI checkpoint)': ['lseend'],
    }.get(model, [])
    for prefix, key in [('variable-array', 'spatex'), ('fixed-4 model, INDEPENDENT', 'spatex-fixed4'),
                        ('6M encoder', 'phasecoder'), ('1.5M encoder, INDEPENDENT', 'phasecoder-1p5m')]:
        if component.startswith(prefix):
            keys = [key]
    if keys:
        paths = [Path('audit/uma16-inference-20261203') / f'size-{key}.json' for key in keys]
        measurements = [json.loads((base / p).read_bytes()) for p in paths]
        for key, m in zip(keys, measurements):
            if m['model'] != key or m['parameters'] <= 0 or sum(m['files_bytes'].values()) != m['checkpoint_bytes']:
                raise ValueError(f'Invalid size evidence for {key}')
        row['parameters_by_checkpoint'] = json.dumps({m['model']: m['parameters'] for m in measurements})
        row['checkpoint_bytes_by_checkpoint'] = json.dumps({m['model']: m['checkpoint_bytes'] for m in measurements})
        row['model_size_receipts'] = json.dumps([str(p) for p in paths])


def main():
    out = []
    for r in ROWS:
        row = {k: r.get(k, '') for k in FIELDS}
        row['five_level_status'], row['training_validation'], row['full_training_estimate'] = five(row)
        if r.get('diff') is not None:
            row['absolute_difference'], row['relative_difference'] = r['diff']()
        update_december_3(row)
        add_checkpoint_sizes(row)
        out.append(row)
    with open(OUT, 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    for row in out:
        print('%-36s %s | %s' % (row['model'], row['absolute_difference'], row['relative_difference']))
    print(len(out), 'rows ->', OUT)


if __name__ == '__main__':
    main()
