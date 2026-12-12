"""Summary of the SPATEX research path (PHASE 4 item 3, extended by the PHASE 5 item 4 coordinator update).

Reads the outputs of recipes/spatex_research_20261130.py under .artifacts/outputs/spatex-research-20261130/ and writes
summary.json there (interface documentation, tables, limits and the RESEARCH BENCHMARK READY verdict). Pass that file to
`spatex_research_20261130.py record --summary-json`. No model call; any Python with numpy.
"""
import json
from pathlib import Path
import statistics as st

PKG = Path(__file__).resolve().parents[1]
OUT = (PKG / '.artifacts').resolve() / 'outputs/spatex-research-20261130'
J = lambda n: json.loads((OUT / n).read_text())

INTERFACE = {
    'entry_points': [
        'pact.inference.load_model(config, checkpoint, device): strict state-dict load, eval mode; requires '
        'model=src.training.network_TACDeFTAN2 and cue_mode=doa_only',
        'pact.inference.extract(model, mixture[B,M,T], mic_xyz[B,M,3], azimuth_deg (scalar or [B]), mic_mask[B,M] '
        'optional) -> [B,M,T] under torch.inference_mode',
        'python -m pact.infer --config --checkpoint --mixture <multichannel WAV> --geometry <JSON {mic_xyz, optional '
        'mic_mask}> --azimuth <deg> --output <new WAV> --device cpu|cuda:0 (one file, batch of one; refuses an '
        'existing output path)'],
    'microphones': 'M slots, 2 <= M <= max_n_mics = 8 (ValueError otherwise: 1, 9 and 12 microphones were rejected); '
                   'mic_mask binary with >= 2 valid per scene; padded slots must hold finite values and give zero '
                   'output; any number 2-8 in one call, the WAV channel order must equal the mic_xyz row order',
    'geometry': 'mic_xyz in metres, any Cartesian frame; the model centres the valid coordinates on their centroid '
                '(normalize_mic_xyz) and uses [relative position (m), position / max radius, max radius]: translation '
                'invariant (checked, 1.8e-5 relative), NOT invariant to the frame orientation, because the azimuth '
                'is read in the same frame',
    'direction': 'azimuth_deg, one scalar per call (per scene), measured from +y toward +x in the mic_xyz frame '
                 '(unit vector [sin az, cos az, 0]) around the array centroid; rounded to integer degrees and taken '
                 'mod 360 (30.4 == 30, 390 == 30 == -330, 30.6 != 30: checked); encoded by the 40-dim cyclic table '
                 '(alpha 80); no elevation argument (training sources lie in the array plane, elevation 0, 1.5-3 m)',
    'sample_rate': '8 kHz. The CLI rejects other rates ("resample all channels together first", exit 2); extract() '
                   'itself does not check the rate. Training audio was resampled with torchaudio Resample (used here '
                   'for LOCATA 48 kHz -> 8 kHz). STFT: 256-sample Hann window, 128 hop (32 ms / 16 ms)',
    'segment_length': 'trained and evaluated on 2 s segments; any T >= 256 samples is accepted and processed in ONE '
                      'pass (no chunking, no streaming); output length == input length (checked for 256, 12345, '
                      '16001 samples)',
    'output': 'multichannel target image: one channel per input channel, same order, the reverberant target image '
              'at that microphone (the training reference); padded/invalid slots are zero; output scaled back by the '
              'same single scalar used for input normalisation, i.e. at the input scale (scale-equivariant, 1.4-1.7e-5 '
              'relative) with inter-channel level ratios kept; the CLI writes 32-bit FLOAT WAV (no clipping, no '
              'per-channel normalisation: the docs say not to normalise channels separately)',
    'pre_processing': 'mixture x mask; zero padding to the STFT grid (rest = win - (hop + T mod win) mod win, plus one '
                      'hop on each side); division by ONE standard deviation computed over all valid channels and '
                      'samples; STFT (centre=True). No resampling, no VAD, no level normalisation per channel, no '
                      'enrollment (speaker branch fed zeros in doa_only mode)',
    'post_processing': 'iSTFT, removal of the padding, multiplication by the same standard deviation, x mask. q/k/v '
                       'of every attention are cast to float16 (also on CPU)',
    'long_inputs': 'none in the official code: pact.infer and extract() run the whole file at once; run_testsets '
                   'uses fixed 2 s segments. The temporal co-attention builds float32 logits [M, 129, 4, T, T] '
                   '(T = STFT frames), so memory grows with M x T^2',
    'oracle_information': 'the target direction (azimuth) and the microphone coordinates must be supplied; the '
                          'model does not estimate the direction (an oracle or external DOA estimate is required); '
                          'paper Fig. 2: tolerant to cue errors up to about 10 degrees on the fixed 4-mic array',
    'moving_talkers': 'not supported: one fixed azimuth per call, one static geometry per call, and the paper/training '
                      'use static sources only; a moving talker would need external tracking plus short calls '
                      '(non-official), each with its own azimuth',
    'overlapping_talkers': 'one target per call; all other talkers are treated as interference and suppressed (trained '
                           'with 1 target + 2 interferers, interferer SIR -5..5 dB, >= 15 degree separation, no added '
                           'noise); several targets need one call per direction; when the steered direction is empty '
                           'the output is near silence (LOCATA sweep: about -24 to -45 dB re input)',
    'geometry_constraints': 'no aperture/spacing check in the code; trained on horizontal (z = 0) linear and square-'
                            'grid arrays with 2.5-8 cm neighbour spacing (linear aperture up to 0.56 m with 8 mics), '
                            'validated by the authors on sparse grids and random arrays with 5-25 cm aperture and '
                            'z spread x 0.2 (near-planar); 3-D coordinates are accepted by the interface but 3-D arrays '
                            'were never trained or evaluated; minimum training spacing 2.5 cm; units metres',
}


def mic_table():
    rows = J('mics.json')['rows']
    out = []
    for sub in ('3_var_match', '4_var_unmatch'):
        for n in range(2, 9):
            rs = [r for r in rows if r['subset'] == sub and r['n_mics'] == n]
            lv = [d for r in rs for d in r['output_minus_reference_db']]
            m = lambda k, c: st.mean(r[k][c] for r in rs)
            first = rs[0]
            out.append(dict(
                subset=sub, n_mics=n, scenes=[r['scene'] for r in rs],
                geometries=sorted({r['geometry'] for r in rs}),
                aperture_m=[round(min(r['aperture_m'] for r in rs), 3), round(max(r['aperture_m'] for r in rs), 3)],
                shapes_in_out=sorted({(tuple(r['input_shape']), tuple(r['output_shape'])) for r in rs}),
                same_channel_count=all(r['input_shape'] == r['output_shape'] for r in rs),
                nan=sum(r['nan'] for r in rs), inf=sum(r['inf'] for r in rs),
                output_peak_max=max(r['output_peak'] for r in rs),
                output_minus_reference_level_db=dict(mean=st.mean(lv), min=min(lv), max=max(lv)),
                dILD_dB=dict(output_vs_reference=m('cues_output_vs_reference', 'dILD_dB'),
                             mixture_vs_reference=m('cues_mixture_vs_reference', 'dILD_dB'),
                             output_vs_mixture=m('cues_output_vs_mixture', 'dILD_dB')),
                dIPD_rad=dict(output_vs_reference=m('cues_output_vs_reference', 'dIPD_rad'),
                              mixture_vs_reference=m('cues_mixture_vs_reference', 'dIPD_rad'),
                              output_vs_mixture=m('cues_output_vs_mixture', 'dIPD_rad')),
                sanity_ref_channel_si_snri_db=[round(r['sanity_ref_channel_si_snr_db']['improvement'], 2) for r in rs],
                padded_8_slots_rel_max_diff=first['padded_8_slots']['rel_max_diff'],
                padded_slots_zero=first['padded_8_slots']['padded_slots_all_zero'],
                channel_reversal_rel_max_diff=first['channel_reversal']['rel_max_diff'],
                cpu_seconds_mean=st.mean(r['seconds_cpu'] for r in rs)))
    return out


def speed_table():
    g = J('speed-gpu.json')
    c = J('speed-cpu.json')
    rows = []
    for r in g['cases']:
        rows.append(dict(device='cuda (RTX 5080 16 GB, torch 2.8.0+cu128)', n_mics=r['n_mics'],
                         seconds=r['seconds_audio'], stft_frames=r['predicted']['frames'],
                         predicted_coattention_logits_gib=round(r['predicted']['logits_gib'], 2),
                         median_s=r.get('median_s'), rtf=r.get('rtf'), warmup_first_call_s=r.get('first_call_s'),
                         peak_allocated_mib=round(r['peak_allocated_mib']), peak_reserved_mib=round(r['peak_reserved_mib']),
                         nvidia_smi_process_peak_mib=r['nvidia_smi_process_peak_mib'],
                         out_of_memory=r.get('out_of_memory', '')[:120] or None))
    for r in c['cases']:
        rows.append(dict(device='cpu (torch 2.4.1+cpu, 2 threads, nice 10)', n_mics=r['n_mics'],
                         seconds=r['seconds_audio'], median_s=r['median_s'], rtf=r['rtf'],
                         warmup_first_call_s=r['first_call_s'], peak_rss_mib=round(r['ru_maxrss_mib_after'])))
    return dict(rows=rows, gpu_reps=g['reps'], gpu_global_warmup_s=g.get('global_warmup_s'),
                gpu_device_memory_model_loaded_mib=g.get('device_memory_model_loaded_mib'),
                note='median of 5 timed calls after one warm-up call per case (plus one global warm-up), '
                     'torch.cuda.synchronize() before and after each call; peak VRAM by reset_peak_memory_stats / '
                     'max_memory_allocated per case and nvidia-smi per-process sampling every 100 ms. The "samples" '
                     'field of each speed-gpu.json row was overwritten by the output element count (M x T); the '
                     'per-channel length is seconds x 8000.')


def locata_table():
    a = J('locata-analysis.json')
    run = J('locata-run-cpu.json')
    rows = []
    for rec, v in a['recordings'].items():
        dirs = run['recordings'][rec]['directions_mics1_8']
        sweep = {s['source']: s for s in v.get('sweep_summary', [])}
        for i, (name, t) in enumerate(v['targets'].items()):
            d = t['output_minus_input_db']
            rows.append(dict(
                recording=rec, target=name, azimuth_deg=round(dirs[i]['azimuth_deg'], 1),
                elevation_deg=round(dirs[i]['elevation_deg'], 1), distance_m=round(dirs[i]['distance_m'], 2),
                n_sources=len(v['targets']),
                target_change_db=round(d['target'], 1),
                interferer_change_db=[round(x, 1) for x in d.get('interferers', [])],
                residual_change_db=round(d['residual'], 1),
                target_to_interferers_db_in_out=[round(t['input'].get('target_to_interferers_db', float('nan')), 1),
                                                 round(t['output_cpu'].get('target_to_interferers_db', float('nan')), 1)],
                target_to_rest_db_in_out=[round(t['input']['target_to_rest_db'], 1),
                                          round(t['output_cpu']['target_to_rest_db'], 1)],
                srp_phat_output_deg=round(t['srp_phat_output']['est_azimuth_deg'], 1),
                sweep_argmax_deg=sweep.get(name, {}).get('argmax_azimuth_deg'),
                sweep_best_db_re_input=round(sweep.get(name, {}).get('max_over_sweep_db_re_input', float('nan')), 1),
                frame_rotation_trr_change_db=[round(x['target_to_rest_minus_input_db'], 1) for x in t.get('frame_rotation', [])],
                mics1_4=t.get('mics4', {}).get('output_minus_input_db'),
                chunked_2s=t.get('chunked_2s', {}).get('output_minus_input_db'),
                chunked_vs_whole_snr_db=t.get('chunked_2s', {}).get('vs_whole_snr_db'),
                gpu_vs_cpu_snr_db=t.get('gpu_vs_cpu', {}).get('snr_db'),
                cue_error_target_component=t['cues_output_target_component_vs_input_target_component'],
                finite=t['levels']['finite'], input_peak=t['levels']['input_peak'], output_peak=t['levels']['output_peak']))
    truth = {rec: v['srp_phat_input_source_images'] for rec, v in a['recordings'].items()}
    sectors = {}
    for rec, v in a['recordings'].items():
        if 'sweep' in v:
            inp = v['input_mics1_8']['total_db']
            sectors[rec] = [s['azimuth_deg'] for s in v['sweep'] if s['total_db'] - inp > -10]
    return dict(rows=rows, srp_phat_truth_check=truth, steering_azimuths_with_output_above_minus10db=sectors,
                null_floor_db_re_total={rec: v['null_control_input_db_re_total'] for rec, v in a['recordings'].items()})


def rotation_table():
    r = J('rotation-synthetic.json')['rows']
    d = [x['si_snri'] - row['si_snri_unrotated'] for row in r for x in row['rotations']]
    snr = [x['snr_vs_unrotated_db'] for row in r for x in row['rotations']]
    return dict(scenes=len(r), si_snri_change_db=dict(mean=st.mean(d), min=min(d), max=max(d)),
                output_snr_vs_unrotated_db=dict(min=min(snr), median=st.median(snr)),
                rows=[dict(scene=f"{x['subset']}/{x['scene']}", n=x['n_mics'], geometry=x['geometry'],
                           unrotated=round(x['si_snri_unrotated'], 2),
                           rotated=[round(y['si_snri'], 2) for y in x['rotations']]) for x in r])


def main():
    s = dict(interface=INTERFACE, mic_count_table=mic_table(), speed_memory=speed_table(),
             locata=locata_table(), rotation_synthetic=rotation_table())
    s['reference_availability'] = (
        'LOCATA gives the array recordings, the dry loudspeaker signals (audio_source_*.wav), positions, VAD and '
        'timestamps, but no per-microphone target image (reverberant or direct path). The other local multichannel '
        'corpora either are real recordings without per-microphone source images (AMI, AliMeeting far 8-ch, AISHELL-4, '
        'NOTSOFAR, RSL2019 6-ch single-source localisation recordings, LOCATA Task 3) or are simulated (SMS-WSJ room '
        'release / UNSSOR demos, the SPATEX author demo scenes, ArrayDPS). So no real-recording reference image exists '
        'locally: the LOCATA result is kept as "runs on real recordings" plus an estimated, model-independent '
        'least-squares energy measure, and separation quality stays the VERIFIED Track B result on official-generator '
        'scenes (13.205 / 14.404 / 13.460 dB reference SI-SNRi), which was not re-run.')
    s['disclosures'] = [
        'interface.json, mics.json, locata-run-cpu.json and speed-cpu.json were written by the runner before the '
        'coordinator update (PHASE 5 item 4); the later edits added the SPATEX_GPU_DONE marker, the GPU speed grid, '
        'NaN/Inf/clipping counts, the SRP-PHAT truth check in locata-analyze and the rotation-synthetic control; they '
        'did not change the code paths that produced those four files. Clipping counts of those outputs come from the '
        'record step (stored WAV/npz). The runner hash in the record is the final version.',
        'A first GPU job (queued 22:38, never started: it was still waiting for the lease) was cancelled at 23:03 '
        'after the coordinator update; GPU_DONE was never created by this work; SPATEX_GPU_DONE was created at 23:18:57.',
        'GPU session 23:12:36-23:18:57 (382 s) under both leases; GPU environment torch 2.8.0+cu128 (disclosed '
        'deviation); CPU results with the pinned torch 2.4.1 env, 2 threads, nice 10.',
        'The 30 s and 60 s cases ran out of memory on the 16 GB GPU at 4 and 8 microphones (also 15 s at 4 and 10 s at '
        '8 microphones); they were not run on CPU (predicted logits 27-217 GiB would break the 20 GiB MemAvailable rule).',
        'LOCATA: only the NAO array (benchmark2) is available locally; mics 1-8 by the repository rule (first eight), '
        'not chosen by score; mics 1-4 as the secondary subset; all five public dev Task 1/2 recordings, whole files '
        '(3.2-6.3 s).',
        'dev/task2/recording3 is not interpretable with confidence: its dry-source signals align at lag ~0 (the other '
        'four recordings at ~400 samples = 50 ms), the PhaseCoder Track B truth check gave its worst fit for '
        'loudspeaker1 (3.6 samples, corr 0.62) and could not check loudspeakers 2-3, and the model-independent '
        'SRP-PHAT of the fitted source images points about 16-17 degrees away from the truth with loudspeakers 1/2 '
        'apparently swapped.',
        'Energy measure on LOCATA = least-squares projection on the dry loudspeaker signals (64 ms FIR per source and '
        'channel): an estimate, not a reference; null-control floor -20 to -27 dB re total, so suppressions near '
        '-20 to -25 dB are floor-limited lower bounds.',
        'The rotation-synthetic control was added after the LOCATA frame-rotation diagnostic showed frame dependence '
        '(diagnostic, not a registered metric).',
        'One of 42 mic-count scenes fails (4_var_unmatch/000034, 2-mic sparse array, 17 cm aperture: sanity SI-SNRi '
        '-22.8 dB, wrong talker extracted); selection was fixed by name before running.']
    s['verdict'] = dict(
        research_benchmark_ready='NO for real multichannel recordings; SCOPED YES only for simulated / '
                                 'official-generator-type scenes',
        validated_inputs='8 kHz float waveforms [M,T], M = 2..8 (1, 9, 12 rejected), channel order free but equal to the '
                         'coordinate order (permutation-equivariant), padded 8-slot masks equivalent to unpadded calls, '
                         'coordinates in metres in any translated frame, azimuth from +y toward +x in that frame '
                         '(integer degrees, mod 360), T >= 256',
        validated_outputs='M-channel target image at the input scale; no NaN/Inf; level within about 1 dB of the '
                          'reference image; inter-channel cues kept on synthetic scenes (dILD 0.04-0.32 dB and dIPD '
                          '0.58-0.93 rad vs reference, mixture 0.09-0.56 dB / 0.84-1.14 rad); the official CLI equals '
                          'extract() bit for bit; GPU vs CPU outputs agree (LOCATA 49-80 dB SNR)',
        conditions_for_scoped_use=['oracle target azimuth in the array frame (no DOA estimation; tolerance about 10 '
                                   'degrees per the paper)', 'static talkers, one target per call, simultaneous '
                                   'interferers >= 15 degrees apart, no added noise in training',
                                   'horizontal linear / planar / sparse / random arrays, 2.5-8 cm spacing or 5-25 cm '
                                   'aperture, sources in the array plane at 1.5-3 m', '2-8 microphones',
                                   'offline only: whole input in one pass; at most about 6 s (8 mics) or 10 s (4 mics) '
                                   'per call on a 16 GB GPU, 2 s segments as in the official evaluation; longer audio '
                                   'needs non-official chunking', 'quantitative quality only from Track B (13.205 / '
                                   '14.404 / 13.460 dB reference SI-SNRi, 500 scenes per subset)'],
        blockers_for_real_data=['on the only real array with official geometry and truth available locally (LOCATA '
                                'NAO, 3-D head array) direction conditioning is unreliable: targets at 11-27 degrees '
                                'are extracted (+22-24 dB target-to-interferer change, target within 1 dB) but targets '
                                'at 55.8 and 301.7 degrees are suppressed by 30-37 dB at every steering angle; output '
                                'energy appears only for steering in about 335-35 degrees; the result changes with the '
                                'orientation of the coordinate frame (14-24 dB loss) whereas synthetic horizontal '
                                'arrays are nearly frame-invariant (12/14 scenes within 1.1 dB)',
                                'no real-recording reference image locally, so no separation-quality number on real data',
                                'no real recording from a horizontal linear/planar array of the training family with '
                                'official geometry and truth is available locally (LOCATA DICIT/Eigenmike/hearing-aid '
                                'arrays not downloaded)',
                                'no streaming: non-causal full-sequence attention and centred STFT, memory O(M T^2), '
                                '30 s and 60 s inputs do not fit 16 GB', '8 kHz only; at most 8 microphones per call'])
    (OUT / 'summary.json').write_text(json.dumps(s, indent=1, default=str) + '\n')
    print('wrote', OUT / 'summary.json')


if __name__ == '__main__':
    main()
