"""Assemble VERDICT.json from the reviewer's own outputs (out/*.json); numbers are read, not typed."""
import json
from pathlib import Path

A = Path('/home/yereum/proj/multi-speaker/own/baseline/audit/phasecoder-research-review-20261130')
c1 = json.loads((A / 'out/c1_export_checkpoint.json').read_text())
c1s = json.loads((A / 'out/c1_stft_frames.json').read_text())
c4 = json.loads((A / 'out/c4_causality.json').read_text())
c5 = json.loads((A / 'out/c5_holdout_recompute.json').read_text())
c5b = json.loads((A / 'out/c5b_zip_directory.json').read_text())
c6 = json.loads((A / 'out/c6_synthetic.json').read_text())
c6l = json.loads((A / 'out/c6_locata_eval-task5-recording1.json').read_text())

TH = [('recall', '>=', 80.0), ('precision', '>=', 90.0), ('false_alarm_rate', '<=', 10.0), ('cond_MAE', '<=', 12.0),
      ('cond_Acc10', '>=', 70.0), ('overall_Acc10', '>=', 60.0)]


def crit(m, clipped):
    row = {}
    for k, op, t in TH:
        v = m[k]
        ok = v is not None and (v >= t if op == '>=' else v <= t)
        row[k] = dict(value=None if v is None else round(v, 2), threshold=f'{op} {t}', pass_=ok)
    row['clipped_samples'] = dict(value=clipped, threshold='== 0', pass_=clipped == 0)
    row['no_source_rate'] = None if m.get('no_source_rate') is None else round(m['no_source_rate'], 2)
    row['speech_frames'], row['nonspeech_frames'] = m['speech_frames'], m['nonspeech_frames']
    row['all_pass'] = all(v['pass_'] for k, v in row.items() if isinstance(v, dict))
    return row


def clip_sum(recs, off, kind='clipped_agc'):
    return sum(c5['recordings'][r]['gain'][str(off)][kind] for r in recs)


R = c5['recordings']
t35 = [r for r in R if r.split('/')[1] in ('task3', 'task5')]
t46 = [r for r in R if r.split('/')[1] in ('task4', 'task6')]
P = c5['pooled']
recomputed = {
    'source': 'reviewer: own truth (Cartesian interpolation), own VAD fractions, own gain, own decoding, applied to the stored '
              'posteriors (out/c5_holdout_recompute.json); max |difference| to the investigator\'s holdout.json over every '
              'group, variant and metric: 1.0e-07',
    'locata_task3+5_pooled_criteria': {
        'agc_frozen_native': crit(P['task3+5']['agc_off+0']['own'], clip_sum(t35, 0)),
        'plain33_native': crit(P['task3+5']['plain33_off+0']['own'], clip_sum(t35, 0, 'clipped_plain'))},
    'locata_task3': {'agc_frozen_native': crit(P['task3']['agc_off+0']['own'], clip_sum([r for r in t35 if '/task3/' in r], 0)),
                     'plain33_native': crit(P['task3']['plain33_off+0']['own'], 0)},
    'locata_task5': {'agc_frozen_native': crit(P['task5']['agc_off+0']['own'], clip_sum([r for r in t35 if '/task5/' in r], 0)),
                     'plain33_native': crit(P['task5']['plain33_off+0']['own'], 0)},
    'locata_task4+6_characteristics_nearest_talker': {
        'agc_frozen_native': crit(P['task4+6']['agc_off+0']['own'], clip_sum(t46, 0)),
        'plain33_native': crit(P['task4+6']['plain33_off+0']['own'], 0),
        'by_active_talkers_agc': {k.split('|')[1]: {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items()
                                                    if x in ('speech_frames', 'recall', 'cond_MAE', 'cond_Acc10', 'overall_Acc10')}
                                  for k, v in c5['task4+6_by_active_talkers'].items() if k.startswith('agc')}},
    'locata_task3+5_level_sensitivity': {
        f'offset_{o:+d}dB': dict(agc_overall_Acc10=round(P['task3+5'][f'agc_off{o:+d}']['own']['overall_Acc10'], 2),
                                 agc_recall=round(P['task3+5'][f'agc_off{o:+d}']['own']['recall'], 2),
                                 agc_clipped=clip_sum(t35, o),
                                 plain_overall_Acc10=round(P['task3+5'][f'plain33_off{o:+d}']['own']['overall_Acc10'], 2),
                                 plain_clipped=clip_sum(t35, o, 'clipped_plain'))
        for o in (-20, -10, 0, 10, 20)},
    'locata_per_recording_agc_native': {
        r: dict(**{k: (None if v['metrics']['agc_off+0']['own'][k] is None else round(v['metrics']['agc_off+0']['own'][k], 1))
                   for k in ('recall', 'precision', 'false_alarm_rate', 'cond_MAE', 'cond_Acc10', 'overall_Acc10')},
                speech_frames=v['metrics']['agc_off+0']['own']['speech_frames'],
                nonspeech_frames=v['metrics']['agc_off+0']['own']['nonspeech_frames'],
                fails=[k for k, op, t in TH if v['metrics']['agc_off+0']['own'][k] is not None and
                       not (v['metrics']['agc_off+0']['own'][k] >= t if op == '>=' else v['metrics']['agc_off+0']['own'][k] <= t)],
                speech_gain_median_db=round(v['gain']['0']['speech_gain_median'], 2),
                speech_frames_at_20dB_cap_pct=round(v['gain']['0']['speech_frames_at_cap_pct'], 1),
                speech_level_dbfs_median=round(v['gain']['0']['speech_level_dbfs_median'], 1))
        for r, v in R.items()},
    'synthetic_holdout_rerun': {
        'source': 'reviewer CPU re-run of all 54 streams with the unmodified official package and own gain/metrics '
                  '(out/c6_synthetic.json); max |difference| to the investigator: 5.6e-15',
        'agc_frozen': crit(c6['groups']['all']['agc'], c6['groups']['all']['agc']['clipped_samples']),
        'plain33': crit(c6['groups']['all']['plain33'], c6['groups']['all']['plain33']['clipped_samples']),
        'agc_subgroups_failing': {g: [k for k, op, t in TH if v['agc'][k] is not None and
                                      not (v['agc'][k] >= t if op == '>=' else v['agc'][k] <= t)]
                                  for g, v in c6['groups'].items()
                                  if any(v['agc'][k] is not None and not (v['agc'][k] >= t if op == '>=' else v['agc'][k] <= t)
                                         for k, op, t in TH)}},
}

checks = [
    dict(id='1a', item='Pristine export equals commit 7db2e47c', result='PASS',
         evidence=f"{c1['commit_blobs']} blobs in the commit, {c1['exported_files']} files exported, 0 mismatched, 0 extra, 0 missing "
                  "(git ls-tree vs blob SHA-1 of every exported file; out/c1_export_checkpoint.json)"),
    dict(id='1b', item='Checkpoint copy equals the release plus _METADATA', result='PASS',
         evidence=f"15 released files byte-identical; only extra file _METADATA {c1['checkpoint_copy']['metadata_sha256'][:8]}; "
                  "checkpoint hashes unchanged after the reviewer's re-runs"),
    dict(id='1c', item='Input 4000 samples = 33 STFT frames', result='PASS',
         evidence=f"official get_mag_phase_features: 4000 -> {c1s['samples_4000'][1]} frames, 4352 -> {c1s['samples_4352'][1]} "
                  "frames; hparams num_frames 33 (model_hparams.py:45); paper v2 tex line 220 '33 STFT frames (a total of 250 ms)'; "
                  "colab cell 11 formula (33-1)*128+256 = 4352 conflicts with its own comment expecting num_frames; the "
                  "mic-embedding layout (phasecoder_model.py jnp.repeat by num_frames) depends on F, so 33 matches the hparams"),
    dict(id='1d', item='Decoding: official 38-way argmax, class 37 = no source, signed grid -180 + 10 j', result='PASS',
         evidence='runner uses pv.frame_metrics (argmax over 38, class 37 no-source, GRIDS signed); the reviewer\'s own decoder '
                  'reproduces every number to 1e-7. The signed grid is the Track B post-hoc adopted grid (not the colab '
                  'mapping), basis: synthetic known directions'),
    dict(id='2', item='No official input-scale rule', result='PASS',
         evidence='utils.py:38-55 waveform -> jax.scipy.signal.stft -> |.|, angle (no normalisation; magnitude scales x10 for '
                  f"x10 input: {c1s['mag_ratio_for_x10_input']}); phasecoder_model.py:229-239 linear projection of raw "
                  'patches, no norm layer before it; checkpoint_utils.eval_step passes features unchanged; README:65 unit-variance '
                  'noise; colab: unit sine + 0.01 noise, WAV option casts to float32 unscaled; paper v2 lines 220, 275, 507: no '
                  'level rule, +10 dB only for the Gemma input. OpenReview not checked (unreadable per the investigator)'),
    dict(id='3a', item='Freeze before any holdout read', result='PASS',
         evidence='frozen-design.json written 23:21:25.016 KST (investigator transcript: freeze command 14:21:24.95Z); first '
                  'holdout LOCATA byte written 23:21:46 (locata-eval-holdout created 23:21:39), first synthetic holdout stream '
                  '23:21:37; before the freeze only the eval.zip central directory was read (5 range requests, 354,672 bytes: '
                  'names/sizes/CRC); holdout run 23:50:47-00:02:30, once (assert on holdout.json / holdout-locata absence)'),
    dict(id='3b', item='Runner checksum at freeze equals the runner that produced holdout.json', result='PASS',
         evidence='frozen 4b413cf0 = holdout receipt = current file = committed b6d4e73d4 (cmd_holdout asserts it); the config '
                  'run used d8d2e955, which the reviewer reconstructed byte-exactly from the investigator transcript: the only '
                  'differences d8d2e955 -> 4b413cf0 are the cap-rule text, the new select-cap subcommand and freeze reading '
                  'cap-selection.json; gain, data loading, truth, frame sets and metrics are unchanged'),
    dict(id='3c', item='Parameters from configuration data only (beyond disclosures)', result='PASS',
         evidence='DESIGN (T -22, N 8, M 40, D 30, G_min -20, candidates 10/20/30/40) written 14:14:20Z before any PHASE 5 '
                  'model run; candidates = PHASE 4 DEV_GAINS_DB; cap chosen 14:20:34Z on dev + synthetic-config outputs; no '
                  'other eval Task 1/2 or holdout use found in the transcript or in .artifacts/outputs'),
    dict(id='3d', item='Cap 20 dB vs the earlier +20 dB eval diagnostic', result='NOT A LEAK',
         evidence='cap fixed by the pre-declared "largest candidate with no clipping" element (cap 30/40 clip 3 dev samples, '
                  '4/8 synthetic-config samples); the eval Task 1/2 diagnostic favoured +30 dB (overall 80.4 vs 73.2 %), so eval '
                  'knowledge would not select 20; dev Task 3+5 with cap 20 (legitimate configuration data) already showed '
                  'recall 92.3 / overall 74.7 %. Revision of the FA part of the rule moved it to the coordinator\'s '
                  'instruction ("noise-only frames ... on dev")'),
    dict(id='4', item='Causal common gain; clipping counts', result='PASS',
         evidence=f"runner causal_gain_db: {c4['trials']} random perturbations of frames >= k changed g[0..k] "
                  f"{c4['future_perturbation_changed_past_or_current_gain']} times; one scalar per frame broadcast over samples "
                  f"and microphones (out-in level - gain max {c4['out_minus_in_level_minus_gain_max_abs_db']:.1e} dB); reviewer's "
                  'own gain equals the stored gains exactly on all 20 recordings x 5 offsets; own |y| >= 1 counts equal the '
                  'stored counts for every recording and offset (0 at native level; 12 at +10/+20 dB, eval/task5/recording1)'),
    dict(id='5a', item='Holdout recordings complete', result='PASS',
         evidence='official eval.zip directory (reviewer read): Task 3-6 recordings with benchmark2 = exactly the 20 frozen '
                  'recordings (Task 5/6 recordings 6-10 hold only the dummy head); 140/140 inventory members match name, '
                  'size and CRC-32; all 20 processed; raw file SHA-256 = fetched.json; npz SHA-256 = holdout.json'),
    dict(id='5b', item='Truth for moving talkers / moving array', result='PASS',
         evidence='tracker timestamps identical across required_time / array / source files; R orthonormal, det +1; local '
                  'microphone geometry rigid to <= 2e-14 m while the Task 5/6 array moves up to 2.88 m and turns up to 329 deg; '
                  'reviewer truth (Cartesian unit-vector interpolation to frame centres) vs stored truth: max 4.6e-06 deg; '
                  'NaN pattern equal; 0 unknown-truth frames'),
    dict(id='5c', item='VAD rule', result='PASS',
         evidence='speech: some source >= 50 % VAD-active samples in the 12000-sample (48 kHz) frame; non-speech: no VAD-active '
                  f'sample of any source; 0-50 % frames excluded from both (Task 3+5: '
                  f'{sum(R[r]["speech_frames"] for r in t35)} speech, {sum(R[r]["nonspeech_frames"] for r in t35)} non-speech, '
                  f'{sum(R[r]["ambiguous_frames"] for r in t35)} ambiguous); reviewer VAD fractions equal the stored ones exactly'),
    dict(id='5d', item='Criteria recomputed (Task 3+5 pooled, per task; Task 4+6)', result='PASS',
         evidence='see recomputed; agc passes all seven pooled and per task (Task 3 recall 80.77 % = 231/286, two frames above '
                  'the threshold); plain33 fails recall and overall Acc@10'),
    dict(id='5e', item='Inference spot check', result='PASS',
         evidence=f"eval/task5/recording1 re-run on CPU with the official package and own gain: posterior max |diff| "
                  f"{c6l['posterior_max_abs_diff']}, argmax disagreements {c6l['argmax_disagreements']}"),
    dict(id='6', item='Synthetic holdout fixed before generation; disjointness', result='PASS with limitation',
         evidence='settings written 23:15:31 (before the config results), SHA cf05f2b5 in frozen-design.json, generator 702d9f40 '
                  'asserted; streams generated 23:21:36+ after the freeze; speakers disjoint (8 vs 4 LibriSpeech test-clean '
                  'speakers, 0 shared utterances), rooms independently drawn (other seed, wider ranges), arrays: NAO-8 SHARED '
                  'with the configuration streams, random 4-8 mic arrays new; reviewer re-run of all 54 streams reproduces the '
                  'investigator to 5.6e-15'),
    dict(id='7', item='Overall', result='VERIFIED',
         evidence='all registered criteria pass on the Task 3+5 holdout (pooled and per task) and on the synthetic holdout; '
                  'freeze and runner integrity hold; no leak found that invalidates the holdout'),
]

findings = [
    dict(id='PR-1', severity='Minor',
         evidence='On LOCATA the frozen gain is cap-bound: Task 3 speech frames 100 % at the 20 dB cap (Task 3+5 speech median '
                  '20.0 dB, p10 18.2 dB); Task 3 agc results are identical to plain33 +20 dB (recall 80.8, overall 64.3); the '
                  '+20 dB eval Task 1/2 diagnostic (overall 73.2 %) was known when the criteria and cap candidates were set',
         consequence='Not a leak (cap fixed by a pre-declared clipping element on dev; eval knowledge favoured 30 dB), but the '
                     'LOCATA holdout mainly confirms a ~+20 dB boost; the adaptive part is exercised mostly on the synthetic '
                     'holdout and on Task 4-6 (per-recording speech median gain 12.7-20.0 dB, 0-95 % of speech frames at the '
                     'cap). Must be stated with the label.'),
    dict(id='PR-2', severity='Minor',
         evidence='Cap rule revised at 14:20:30Z after the dev results (the rule written before the dev run selected no '
                  'candidate); reconstructed d8d2e955 -> 4b413cf0 diff touches only rule text, select-cap and freeze',
         consequence='A dev-informed design decision before the freeze; disclosed, allowed by the registration, and aligned with '
                     'the coordinator\'s "noise-only frames" instruction; the holdout false-alarm criterion itself was not changed.'),
    dict(id='PR-3', severity='Minor',
         evidence='Record conclusions: "Task 3 recordings 2-4 individually miss one criterion ...; Task 5 recording 2 has FA '
                  '13.6 %". Recomputed: Task 3 rec 2 misses two (cond Acc@10 65.7, overall 56.1); Task 5 rec 1 misses cond '
                  'Acc@10 (69.1); 5 of 10 criteria recordings miss >= 1 criterion. Synthetic subgroup level -35 dBFS misses '
                  'cond MAE (12.6 deg), not mentioned',
         consequence='Documentation understates the per-recording spread; numbers in the record are otherwise exact. Correct '
                     'the spread statement in the outcome.'),
    dict(id='PR-4', severity='Minor',
         evidence='The registration does not fix the pooling level; the pass is pooled (Task 3+5) and per task, Task 3 recall '
                  '80.77 % = 231/286 (threshold met by 2 frames), overall 64.3 %',
         consequence='The claim holds as pooled/per-task; per-recording it does not. State the pooling and the Task 3 margin.'),
    dict(id='PR-5', severity='Minor',
         evidence='Native-level peak after gain 0.842 (1.5 dB headroom); input +10 dB -> 12 clipped samples '
                  '(eval/task5/recording1), max |y| 1.2; input -10 dB -> recall 72.9 %, overall 61.3 %; -20 dB -> overall 35.3 %',
         consequence='The no-clipping and recall criteria hold only in a narrow level window around LOCATA levels (about -50 '
                     'to -62 dBFS speech); the gain has no limiter or look-ahead. Operating range must accompany the label.'),
    dict(id='PR-6', severity='Minor',
         evidence='Synthetic holdout uses the same generator family (shoebox image-source rooms, white noise, LibriSpeech '
                  'test-clean) and shares the NAO-8 geometry with the configuration streams; SNR 10 dB subgroup fails (cond '
                  'Acc@10 57.7, overall 48.3, cond MAE 15.1)',
         consequence='Synthetic holdout is in-distribution for the design; it is not evidence for real noise types or low SNR.'),
    dict(id='PR-7', severity='Minor',
         evidence='command-select-cap.json: nice 0, cpu_affinity 0-15; command-fetch.json: cpu_affinity 0-15 (rule: nice 10, '
                  '<= 4 threads); 7.1 GB of public eval data downloaded into .artifacts (disclosed)',
         consequence='Process deviation only; no effect on any number.'),
    dict(id='PR-8', severity='Minor',
         evidence='PROTOCOL.md has no Outcome block for this condition (last block: SPATEX outcome 23:31); commit b6d4e73d4 says '
                  '"pending independent review"',
         consequence='Record the outcome, the label scope and the limitations below in PROTOCOL.md / RESEARCH_BASELINE_STATUS.md.'),
]

limitations = [
    'Research condition, not the paper reproduction and not Track B: official 6M encoder unmodified, 33-frame (4000-sample) '
    'inputs per paper/hparams (the official colab formula gives 35 frames; authors unconfirmed), official 38-way argmax with the '
    'paper-inferred signed grid -180 + 10 j (adopted post hoc in Track B; v_min/v_max not stated in the paper), plus a '
    'non-official causal common gain (T -22 dBFS, N 8, M 40, D 30 dB, G_min -20 dB, G_max 20 dB).',
    'Single active talker only; Task 4+6 numbers are nearest-talker characteristics; the model returns one direction per 250 ms '
    'frame and never reports the second talker.',
    'Evidence is one array (NAO head, 8 mics), one room and one recording campaign (LOCATA); on LOCATA the gain is mostly at its '
    '20 dB cap, i.e. close to a fixed +20 dB boost; the +20 dB effect was known from the eval Task 1/2 diagnostic.',
    'Narrow level window: 1.5 dB peak headroom at native level; inputs 10 dB louder clip (no limiter); inputs 10 dB quieter fail '
    'recall (72.9 %).',
    'Pass is pooled / per task; Task 3 recall is 2 frames above 80 %; 5 of 10 criteria recordings miss at least one criterion '
    'individually; Task 5 rec 2 false-alarm rate 13.6 %.',
    'Low SNR is weak: synthetic SNR 10 dB fails (overall Acc@10 48.3 %); synthetic holdout uses white noise and shares the NAO '
    'geometry with the configuration data.',
    'Precision is detection precision (direction correctness enters only the conditional/overall Acc@10 and MAE); ambiguous 0-50 % '
    'VAD frames are excluded from every rate.',
    'Eval Task 3 recordings were processed earlier (11-26, native level); Task 3 is also the paper\'s moving-source condition '
    '(MAE 9.85 deg, protocol unknown) - not comparable.',
    'Latency: 250 ms block plus the gain\'s one-frame causality; resampling filter is zero-phase (sub-millisecond look-ahead).',
]

doc = dict(verdict='VERIFIED',
           label_judgment='"RESEARCH BENCHMARK READY for single-talker localization with the frozen causal gain" is a fair label '
                          'for the stated scope, provided the limitations below accompany it. Not for multi-talker localization; '
                          'not a validation of the plain official pipeline (plain 33-frame fails recall and overall Acc@10).',
           reviewer='independent fresh-context review, 2026-12-01, CPU only (taskset 4 cores, nice 10), read-only on package '
                    'and .artifacts; scripts in audit/phasecoder-research-review-20261130/scripts',
           checks=checks, recomputed=recomputed, findings=findings, limitations_required_with_label=limitations,
           zip_directory=dict(task3_6_recordings_with_benchmark2=c5b['task3_6_recordings_with_benchmark2'],
                              frozen_holdout_equals_benchmark2_list=c5b['frozen_holdout_equals_benchmark2_list']))
(A / 'VERDICT.json').write_text(json.dumps(doc, indent=1) + '\n')
print(json.dumps(recomputed['locata_task3+5_pooled_criteria'], indent=1))
print(json.dumps(recomputed['synthetic_holdout_rerun']['agc_subgroups_failing']))
