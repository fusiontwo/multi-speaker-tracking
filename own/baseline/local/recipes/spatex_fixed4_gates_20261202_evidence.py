"""Assemble evidence/inputs/spatex-fixed4-gates-20261202.json: SPATEX fixed-4 training-path checks (7.1, file:line in the
official tree 9d0cd2d5), Gate 2/2b (overlay equivalence), Gate 3 (tiny set), Gate 4 status, Gate 5 preparation. No inference here.
"""
import json
import os
from pathlib import Path

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
G = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-fixed4-retrain-20261202/gates')
E = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-fixed4-retrain-20261202')


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


CHECKS = {
    'architecture_and_config': {
        'finding': 'fixed-4 and variable-array use the identical network (configs/spatex_fixed4.json and configs/spatex_variable.json '
                   'have identical model_params: TACDeFTAN2, 6 DeFTAN blocks, co-attention mean aggregation, TAC every block, static '
                   'geometry embedding, max_n_mics 8, cue_mode doa_only, act 0.1 / ipd 0.15 / coherence 0.03 loss weights). Only '
                   'data and run settings differ.',
        'differences_fixed4_vs_variable': {
            'array': 'n_mics 4 / min 4 / variable_n_mics false, geometry linear only, spacing 0.04 m fixed, sensor error 0, '
                     'geometry_split seen (fixed4 lines 52-55, 57-71) vs 2-8 mics, linear/planar/sparse/random, spacing 0.025-0.08 m, '
                     'sensor error 0.01',
            'epochs': '99 vs 100 (train.py:740 runs start..epochs inclusive -> 100 epochs for fixed-4, 101 for variable)',
            'explicit_in_fixed4_only': 'use_amp, amp_* (init scale 1024), grad_clip_norm 0.5, fail_on_nonfinite, skip_nonfinite_gradients, '
                                       'random_seed 230, validation_seed 42, deterministic false; the variable config relies on '
                                       'defaults (train.py:690 init scale default 65536; grad clip default 0.5 via getattr in the train_epoch call)',
            'n_workers': '64 vs 8 (loader processes only)'},
        'padding': 'fixed-4 scenes are padded to 8 microphone slots (max_n_mics 8; dataset.py:396 _pad_array); masks keep padded '
                   'slots out of every cross-channel op (network_DeFTAN2.py:631, :645, :668 input and residual masking; aggregate_coattention_logits :418-428).'},
    'training_loss': {
        'code': 'network_TACDeFTAN2.py:439 masked_pcm_loss (phase-constrained magnitude, helpers/utils.py:324, |Re|+|Im| STFT L1 per '
                'valid mic, win 256 hop 128) + :446 0.1 x BCE activity (oracle activity :317) + :463 0.15 x IPD + :468 0.03 x coherence '
                '(spatial_losses.py); si_snr / waveform weights 0',
        'check': 'Gate 2b losses equal; Gate 3 loss curve'},
    'target_reference_and_channel_alignment': {
        'code': 'dataset.py:426-484: target = reverberant multichannel target image (target_anechoic false -> rir[0], :526-529), mixture '
                '= same target image + scaled interferer images (:530-540); target and mixture padded with the same _pad_array (:468-469), '
                'so channel m of target is channel m of mixture; loss over valid channels only (network_TACDeFTAN2.py:479-494).'},
    'doa_conditioning': {
        'code': 'dataset.py:319-330 cyclic position encoding of the target azimuth (d_model 40, alpha 80, integer degrees); '
                'network_TACDeFTAN2.py:269 azim_embedding per block, :333-350 _gate multiplies every block input by the DOA gate '
                '(cue_mode doa_only); azimuth from the target source (dataset.py:437-438, min angle gap 15 deg :339-344).',
        'check': 'Gate 3 target-switch test'},
    'snr_rir_generation': {
        'code': 'dataset.py:509-541 reverb path: RT60 U(0.15, 0.7) (:511), room 5-10 x 4-8 x 2.5-4 m (:513), source distance U(1.5, 3) '
                '(:514), pyroomacoustics ShoeBox ISM (inverse Sabine, max order <= 50, :75-118), each interferer scaled to SIR U(-5, 5) dB '
                'relative to the reverberant target (:534-538); 2 interferers; 2-s segments, 3-s enrollment (:433-434).'},
    'optimizer_and_schedule': {
        'code': 'train.py:654 Adam (network_TACDeFTAN2.optimizer) lr 5e-4, wd 0; :663 ReduceLROnPlateau(max, factor 0.1, patience 5, '
                'threshold 0.1 abs, min 5e-6) stepped only from epoch fix_lr_epochs=50 (:809-813); GradScaler fp16 (:705, init 1024, '
                'growth 2000); accumulation path :266-351 (loss / group size :308, unscale + clip 0.5 :313-316, non-finite skip :318-340).'},
    'data_scale_and_ordering': {
        'code': 'num_samples 10,000 scenes per epoch (fixed4 config line 85), 1,000 validation scenes (line 154); every scene is drawn '
                'from seed f(230, epoch, index) (dataset.py:20-25, :417-424; set_epoch :411, called train.py:749); loader shuffles with '
                'a generator re-seeded per epoch (train.py:750-760, :608-622); validation fixed (seed 42, epoch 0).',
        'scale': '100 epochs (train.py:740) x 10,000 = 1,000,000 scenes = 125,000 optimizer steps at batch 8'},
    'checkpoint_save_resume': {
        'code': 'helpers/utils.py:162-196 save (model, Adam, LR scheduler, GradScaler, metric histories), :129-160 load; train.py:724-736 '
                'resume from <start_epoch-1>.pt; :766 refuses to overwrite; per-epoch re-seeding (:750) makes a resumed epoch draw the '
                'same scenes as an uninterrupted run.',
        'check_on_real_run': 'run/0.pt -> resumed epoch 1: Adam step 450 -> 750, GradScaler growth tracker 450 -> 750 (no skipped '
                             'step), scale 1024 restored, LR 5e-4 restored, validation history appended (2 entries) -- train.log '
                             '12:40:59 "Loaded checkpoint ... AMP GradScaler scale after checkpoint load: 1024".'},
}


ADDON = {
    'status': 'DESIGN ONLY (not built, not run; user decision pending: 226 GPU-h, dedicated window, ~5.6 GB disk)',
    'why': 'one official epoch (10,000 scenes) holds the GPU ~2.26 h; the official trainer checkpoints only at epoch end '
           '(train.py:842), so <= 30-min lease holds are impossible without a mid-epoch save/resume',
    'design': [
        'overlay only (train_overlay.py), official tree unchanged; wrap train.train_epoch_accumulated so that, after every K-th '
        'completed accumulation group (optimizer step) and before a deadline, it saves {model, Adam, LR scheduler, GradScaler, '
        'epoch, micro-batches consumed, torch/cuda/python/numpy RNG states, train metric partial sums} to one file overwritten in place '
        '(~56 MB), then exits cleanly',
        'resume: rebuild the epoch exactly as the trainer does (data_train.set_epoch(epoch), set_random_seed(_epoch_seed), loader '
        'generator seeded with _process_seed), restore the saved states, skip the first B consumed micro-batches by iterating the '
        'sampler indices only (no scene generation), restore RNG states, continue the same accumulation group boundary',
        'the epoch-end path (validation, scheduler step, official <epoch>.pt) stays the official code',
        'data-loader workers: scenes are seeded per (seed, epoch, index) (dataset.py:417-424), so skipping indices does not change '
        'later scenes; worker RNG (seed_data_worker) does not affect scene content'],
    'equivalence_check_required_before_use': [
        'E1 (CPU fp32, deterministic): N steps uninterrupted vs the same N steps split at step k (save, new process, resume): '
        'parameters, Adam state, GradScaler state and the next-batch indices bitwise equal; k at an accumulation-group boundary and '
        'one k mid-group (must be refused or handled)',
        'E2 (GPU AMP): same split on GPU; differences no larger than two uninterrupted repeats (non-deterministic kernels)',
        'E3: the epoch-end validation numbers of an uninterrupted short epoch (--n_train_items) and of the split epoch agree within '
        'the E2 floor; the official <epoch>.pt from both paths loads and resumes',
        'E4: dropout/RNG continuity: the dropout masks of the first resumed micro-batch equal those of the uninterrupted run (CPU)'],
}


def main():
    out = {'title': 'SPATEX fixed-4 training path: stage gates (user directive 2026-12-02 18:49)',
           'registration': 'PROTOCOL.md "Registered 2026-12-02 19:03 KST" (appended 18:53, corrected in the next line)',
           'checks_7_1': CHECKS,
           'gate2_overlay_forward_backward': {
               'gpu_fp32': load(E / 'equivalence/gpu_fp32_mb1_4000.json'), 'gpu_amp': load(E / 'equivalence/gpu_amp_mb1_4000.json'),
               'cpu_fp32': load(E / 'equivalence/cpu_fp32_mb1_2000.json')},
           'gate2b_overlay_two_optimizer_steps': {'cpu_fp32': load(G / 'gate2b_optstep_cpu_fp32.json'),
                                                  'gpu_amp': load(G / 'gate2b_optstep_gpu_amp.json')},
           'gate3_tiny_set': load(G / 'gate3_tiny_gpu.json'),
           'gate3_first_broken_point_switch_reference': load(G / 'gate3_switchref.json'),
           'gate4': load(G / 'gate4.json'),
           'gate5_prepared': load(G / 'gate5.json'),
           'gate5_mid_epoch_checkpoint_addon_design': ADDON,
           'gate3_continuation': {h: load(G / ('gate3_hold%d.json' % h)) for h in (1, 2, 3)}}
    (BASE / 'evidence/inputs/spatex-fixed4-gates-20261202.json').write_text(json.dumps(out, indent=1) + '\n')
    print('written', os.path.getsize(BASE / 'evidence/inputs/spatex-fixed4-gates-20261202.json'))


if __name__ == '__main__':
    main()
