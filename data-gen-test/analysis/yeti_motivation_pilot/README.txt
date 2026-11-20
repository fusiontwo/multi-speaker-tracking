Exploratory diagnostics for the YETI 10-output / UMA-16 recording

Reproduce from data-gen-test:
/home/yereum/miniconda3/envs/spatialnet/bin/python pilot_spatial_diagnostics.py recordings/20261111_205142_006869_conference_16ch

pilot_overview.png/.pdf: support, relative microphone level, and pairwise lag fingerprints.
summary.json: measurements and scope.
speaker_support.csv: per-output annotated clip time, normalized word count and turn count.
sample_windows.json: exact 80 one-second windows and their measurements.
relative_channel_levels_db.csv: rows output speakers 1..10, columns microphone inputs 1..16.
pair_lag_fingerprints_samples.csv: same rows, 120 microphone pairs enumerated in summary.json.

Windows are selected using estimated recording times and mapped source speech annotations,
at least 2 seconds away from turn start and 3 seconds from turn end. Each output has eight
non-overlapping one-second windows, evenly sampled from eligible candidates. Channel levels
are centered within each window and median-aggregated per output. This is not an SNR score.
GCC-PHAT uses 300..3500 Hz, a 1024-sample Hann window, 512 hop, 2048 FFT,
averaged cross spectra and an integer lag search of +/-12 samples (16 kHz).
These fingerprints are not calibrated azimuths or independent speaker-location classifications.
Voice, output loudspeaker, position and room transfer are confounded in this recording.
No ASR, diarization, beamforming or separation performance was measured by this script.
The 80 windows are not 80 independent experiments; this remains one room/session.

Recommended first experiment:
Freeze one ASR backend and normalization. Compare the replay source waveform, a preselected
single microphone, fixed 4/16-channel multichannel front ends using predicted activity,
and a separately labelled oracle-activity multichannel diagnostic. Score full recordings
without passing GT text/speaker identity/count to deployment baselines. Use cpWER for full
speaker-attributed scoring, micro/macro per-speaker WER and deletion/inventory diagnostics.
Do not use the original dry waveform as a clean microphone-domain SI-SDR reference.
Evaluate the supplied 15 clean-reference turns separately; report exclusions for full-session
scores rather than counting omitted GT intervals as unlabelled insertions.

Decision points:
1. Little gap between replay-source and room ASR -> choose harder controlled scenes.
2. Large gap, little oracle-channel/enhancement gain -> inspect source, reverberation and ASR.
3. Oracle activity helps, predicted activity fails -> activity/attribution/recovery candidate.
4. Helpful actions also damage correct text -> benefit/harm-aware selective processing candidate.
5. Four microphones match sixteen -> compute/geometry ablation, not automatic novelty.

Follow-up recordings should vary overlap fraction, angular separation and transition length,
and cross voice with output position and loudspeaker hardware. Repeat sessions and hold out
speakers/positions/rooms. Current estimated speech overlap is only about 0.1% of playback,
with 19 long turns and 17 speaker changes, insufficient for robust short-turn/overlap claims.
