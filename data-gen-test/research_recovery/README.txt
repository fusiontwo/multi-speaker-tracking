UMA-16 raw-recovery experiment, 2026-11-11

From the data-gen-test project root:
    bash research_recovery/run_all.sh

This uses the existing local model caches and two Python environments in the
sibling motivation_exp project. It does not train models or play speakers.
Outputs are in experiments/raw_recovery_v1. Inference workers resume JSONs
already present. To change models, source data, or evaluation settings, create
a new experiment/output version rather than mixing new and cached results.

Frozen ASR: faster-whisper large-v3-turbo, English, float16, beam 5, temperature
0, no VAD gating, no previous-text conditioning. Exact model file hashes,
package versions and reference hashes are saved with the results. Silero VAD
is measured separately and never determines the E1 ASR inputs.

Stages:
audit_prepare.py    Bit-exact channel export / PCM hash / clip / receipt audit;
                    declare protocol; prepare continuous real and dry controls.
e1_raw_asr.py       19 full turns x dry + 16 raw channels; GT timing diagnostic.
diarize.py         Frozen DiariZen on continuous Mic 1; --source for source mix,
                    --synthetic for all 202 controlled scenes; no GT count.
e2_spatial.py      All-16-channel GSS with predicted diarization; separately
                    GT activity GSS and measured-delay DAS diagnostics.
prepare_overlap.py 96 physical-channel-preserving synthetic mixtures, 96 matched
                    additional-room-noise controls, 10 isolated controls.
e3_overlap.py      Mic1, fixed front DAS, predicted-diarization GSS,
                    known-target DAS and measured-RTF MVDR diagnostics.
spatial_templates.py
                    Exploratory disjoint-window spatial consistency screen.
report_results.py  CSV tables, machine-readable summaries, PNG/PDF figures.
finalize.py        Completion checks, measured compute ledger, review audio,
                    and final code/reference provenance.
test_contracts.py  Tests for metric accounting, preserved mixture samples,
                    beamforming delay sign and diarization confusion.

Interpretation rules:
- E1 uses 19 complete turns, with 15 unambiguous turns as the primary reference.
  The all-19 plot includes uncertain transcripts, marked by *.
- GT timing, GT GSS masks, best-channel selection and known-target calibrated
  filters are diagnostics. They are not deployment results.
- Predicted GSS uses all 16 channels and only model-predicted speaker activity.
  It is a fixed pipeline, not a fixed-coefficient spatial filter.
- E3 targets are 8 short phrases, including greetings and a question clause;
  they are not 96 independently recorded complete questions.
- Target recovery is >=80% ordered target-token recall in any single output.
  It is lexical evidence, not speaker attribution or perfect transcription.
  Timestamp-constrained recall is also saved. The per-stream cpWER tables count
  every output word, including extra streams, but short clip boundary references
  are approximate word-alignment diagnostics.
- The synthetic level is pooled 16-channel observed B/A component RMS over B's
  support. It includes recorded noise; it is not clean-source physical SIR.
  Noise controls apply the same alpha and support to a speech-free room sample,
  not an assumption that each source's own noise can be exactly subtracted.
- Calibration uses disjoint five-second recordings with a one-second guard,
  but the same room, voice, physical speaker and position remain confounded.
- One scalar is used across channels when mixing. Mono ASR inputs are level
  normalized only AFTER selection/beamforming. No per-channel normalization.
- Review audio is individually normalized for listening. Original 16-channel
  source images and mixtures remain available in synthetic/.
- Measured costs exclude preparation/I/O/plotting and unmeasured initial Silero
  setup. Shared diarization is counted once in the total compute ledger.

Primary implementation references:
https://github.com/SYSTRAN/faster-whisper
https://github.com/BUTSpeechFIT/DiariZen
https://arxiv.org/abs/2409.09408
https://github.com/desh2608/gss
https://arxiv.org/abs/2212.05271
https://github.com/revdotcom/speech-datasets

The known-target RTF MVDR and measured-delay DAS are local diagnostic baselines,
not claims to reproduce a published benchmark. No microphone coordinates,
source azimuths or 30 cm distances were assumed.
