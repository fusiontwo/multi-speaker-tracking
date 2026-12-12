# RECOVER-16 nightly capture

This project automates the plan in `dataset_gen_plan.pptx`. Each night, one natural ICSI meeting or WOLF game is
played through a 30 cm ring of USB speakers (S01–S10) around a UMA-16, and the UMA-16 records it. The night
runs as matched A/B pairs: A is the original, and B changes exactly one thing.

**The schedule is the deck's:** night 01 on 2026-11-25, then nights 02–14 from 12-03 to 12-15 (no completed night between them; the 12-02 N02 probe ended before the first episode), 01:00–09:00 KST. On a date without a night, the 01:00 timer does nothing.

## Commands (`.venv/bin/python -m recover16 …`)

| command | what it does |
|---|---|
| `build` | Builds every source's playback program once and freezes every night's A/B plan (`data/NXX_date/plan.json`). Makes no sound. |
| `run` | Nightly entry point, started by the systemd timer at 01:00 (and at boot, to resume an interrupted night). |
| `check` | Makes no sound. Lists the speakers by USB port and prints 3 s of UMA-16 idle levels. |
| `playback-preflight --date 2026-12-04` | Reads the scheduled plan, checks for UMA-16 and enough Jieli outputs, then writes 250 ms of silence to the ALSA ring. Exit 0 means the playback stream opened. The nightly audible probe verifies the physical positions. |
| `probe` | **Audible.** Every speaker plays a short sweep and noise burst; each one's direction is mapped to its S slot. |
| `restore DIR` | Rebuilds the original capture WAVs of every `.wv` under DIR (a night or episode), byte for byte. |

Install the schedule once:

```
systemctl --user link $PWD/systemd/recover16.service $PWD/systemd/recover16.timer
systemctl --user enable --now recover16.timer && systemctl --user enable recover16.service
```

## One night

1. **01:00 probe.** PipeWire releases the rig and every speaker is set to the same hardware volume. Each
   speaker then plays a sweep and a noise burst. The DOA measured on the UMA-16 maps the speaker to its slot
   (S01 at 95° in the UMA frame, then −36° per slot). The probe also checks SNR, idle level and clipping on all
   16 mics, and it calibrates the spatial features.
2. **01:25–04:25 and 04:40–07:40.** Pairs run in A B / B A order. ICSI pairs are 45 min × 4; WOLF pairs are
   30 min × 6.
   - All speakers play from one `aplay` on an ALSA `multi` device, so they start together. The audio is fed by
     a memory-locked process with a 30 s read-ahead.
   - The UMA-16 is recorded as raw 16 kHz, 16-channel S32_LE audio in sample-exact 5-minute WAV chunks.
   - A pair stops being scheduled once it would end after 08:00.
   - If an episode fails, that pair is quarantined and the speakers are probed again.
   - After a reboot, the night resumes with a new pair. After a crash, the service restarts itself after 60 s.
   - If the probe itself fails (e.g. the UMA-16 cannot be opened), it is retried up to 3 times, 5 min apart.
3. **Mid-night break and the end of the night.** Each episode is checked with its sync sweeps: every speaker's
   start and end sweep must come from its own direction, the start spread must be ≤ 10 ms, and the clock drift,
   capture overruns and dead mics are recorded.
4. **End of the night only.** The spatial features are extracted: `X[T, 10 slots, 4 mic subsets, 10 features]`
   at 100 ms (deck slides 9–12). `manifest.json` (with SHA-256 hashes), `SUMMARY.md` and `data/REPORT.md` are
   written. Then every 5-minute WAV is replaced by a lossless WavPack copy (`.wv`, about half the size). A WAV
   is deleted only once the copy reproduces its SHA-256 in `manifest.json`. If a reboot interrupts this step, it is
   completed at the next start (daytime boot, or the end of the next night).

## Calendar and B intervention (`nights.json`)

Target, key-interferer/reference and standby slots are the ones colour-coded on each night's slide. The other
participants are spread over the free slots by a per-night permutation (daily remap, slide 7). The rules are
in `recover16/design.py`; the frozen result is in `data/NXX_date/plan.json`.

| night | date | source | target / key / standby slots | B (A is always the original at 0 dB) |
|---|---|---|---|---|
| 01 | 11-25 | ICSI Bmr031 (N=9) | S01 S06 / S03 / – | none: B = A, which measures repeatability |
| 02 | 12-03 | Bmr031 | S08 / S02 S07 / – | least-speech participant at −9 dB for the whole content |
| 03 | 12-04 | Bmr019 (RANK02, N=9) | S03 / S01 S02 / – | only the target's 0.3–1 s utterances at −6 dB |
| 04 | 12-05 | Bmr019 | **S10** / S02 S05 / – | 3 s from every return after ≥ 120 s of silence at −9 dB |
| 05 | 12-06 | Bmr011 (N=8) | S01 S06 / S03 S09 / – | the new leader of the first lasting leader change, −6 dB while leading |
| 06 | 12-07 | Bmr031 | S01 / S06 / S02 | the key interferer alone moves from S06 (180°) to S02 (36°); S02 is silent in A, S06 in B |
| 07 | 12-08 | WOLF wolf_1 (10 players) | S03 S07 / S01 S06 / – | least-speech player, −6 dB only while overlapping |
| 08 | 12-09 | Buw001 (N=8), MISP fallback | S04 / S01 S05 / S09 S10 | least-speech participant at −9 dB |
| 09 | 12-10 | Bmr028 (N=8, most overlap) | S02 S07 / S01 S03 / – | least-speech participant, −6 dB only in real overlaps |
| 10 | 12-11 | Bmr019 (N=9) | S03 / S01 S07 / S10 | from the middle of its longest silence, the target plays from S10 |
| 11 | 12-12 | WOLF wolf_2 | S04 S08 / S01 S05 / – | the two least-speech players, alternately −6 dB over their overlaps |
| 12 | 12-13 | Bmr007 (N=8), MISP fallback | S06 / S01 S03 / S09 S10 | intermittent participant at −9 dB |
| 13 | 12-14 | WOLF wolf_3 | S02 S09 / S04 S07 / – | least-speech player at −6 dB; **the UMA-16 is rotated 45°** |
| 14 | 12-15 | Bro024 (holdout, N=8) | S05 / S01 S07 / – | least-speech participant never heard on an earlier night, −6 dB |

Nights 06, 07, 10, 11 and 13 need all 10 speakers; night 04 needs S10 (S09 stays free). Unique source material: 7 ICSI × 45 min + 3 WOLF × 30 min
= 6.75 h. The 84 h are repetitions of it (slide 30).

**Deviations from the deck, and why:**

- **MISP-Meeting is not available locally**, so nights 08 and 12 use ICSI 8-person meetings, as the deck
  allows.
- **Bed016 and Bmr012 fail admission.** Bed016 has only 6 own channels; Bmr012 is shorter than 45 min and has
  shared mics. RANK02 = Bmr019 is used instead.
- **Buw001 has no lasting change of leader**, so it fails rule 05 for night 05. Bmr011 is used instead
  (me013 leads for 10 min, then fe008). Bmr005 was rejected: one of its 8 speakers says only 1.3 s, so only 7
  are active (slide 30 QA 02).
- **The holdout Bro024 has one speaker with only 3.5 s** of speech (7 of 8 have ≥ 10 s). It is kept, because it is
  the only admissible meeting with unseen speakers. Bmr019 likewise has one 0.5 s speaker (8 of 9 have ≥ 10 s).
  `data/REPORT.md` lists both counts for every night.
- **Buw001 is not overlap-dense** (17 % of speech time), so night 09 uses Bmr028 (29 %, the highest of all
  candidates).
- **The holdout (night 14) is Bro024.** It is the only admissible meeting where most speakers (5 of 8) were not
  used before.
- **Headset leakage is measured, not used to reject a source** (`crosstalk_db`, slide 30 QA 03). Gating removes
  it outside each participant's own speech; inside, it plays along. The strongest: Bmr007 me013 at −7.6 dB
  (night 12), wolf_2 B at −11 dB (night 11).
- **`gcc_peak_score`** is the height of the PHAT-normalised GCC peak within one sample of the expected delay
  (1 = perfectly sharp and on time), a simple reading of the deck's "local peak sharpness". Units and signs of all
  10 features are in the H5 attribute `units`.
- **WOLF has no human transcript.** Its speech segments come from a headset energy VAD with crosstalk rejection.
  Slide 30 QA 01 therefore holds for ICSI only: WOLF nights can be used for speaker and spatial evaluation, but
  not for WER until a transcript exists.
- **0 dB** means each participant's calibrated level: active speech at −27 dBFS. The raw headset gains of the
  corpora are arbitrary. The few loud events (pops, bumps, laughs) that would exceed −1 dBFS are turned down
  locally by a smooth limiter, typically for well under 1 s per 45 min (`limited_ms` and `limit_max_db` in
  `program.json`). A single click no longer turns a whole participant down by up to 16 dB.
- **A sparse target needs ≥ 20 s of words.** Near-silent participants (e.g. 3.5 s) are skipped.
- **Spatial features are extracted after the capture**, at the end of the night (slide 8: heavy extraction runs
  after the chunks are sealed), not live in 30 s flushes as slide 11 draws it. This keeps playback safe from CPU
  and memory stalls. Each 5-minute H5 file is written atomically (in 30 s HDF5 chunks), and an interrupted
  extraction resumes where it stopped.
- **Capture chunks are kept as lossless WavPack, not WAV** (slides 10–11), because 14 nights of WAV do not fit
  on the disk. Every sample is unchanged: `restore` rebuilds each WAV byte for byte, so its SHA-256 matches the
  manifest.
- **The deck disagrees on night 13's rotation**: slides 7 and 14 say 90°, slides 11 and 27 say 45°. 45° is used,
  as the night's own slide specifies (it also breaks the 4×4 array's 90° symmetry). For 90°, set
  `uma_rotation_deg` to 90.

**Manual steps:**

- The 10th speaker was installed on 11-29 at the S06 position (hub port 4.4.2.2). It is another Jieli model
  ("USB Composite Device") that starts ~47 ms earlier than the others; the probe measures that every night and
  playback delays it to match (`delay_frames` in probe.json, `delays_frames` in episode.json).
- On 12-13 before leaving, rotate the UMA-16 **45° counter-clockwise seen from above**. If you turned it the
  other way, set `uma_rotation_deg` to −45 in `nights.json`.
- On 12-14 before leaving, rotate it back.

The probe checks the rotation: if most speakers land in different slots than on the previous night, the night
aborts.

## Files

```
nights.json                   calendar, sources, rules
recover16/rig.py              speakers / UMA-16 / synchronized playback / capture
recover16/program.py          source admission (window choice) and playback programs
recover16/design.py           per-night A/B plan from the source's speech segments
recover16/qc.py               probe, per-episode sync QC, night summary
recover16/features.py         spatial feature log (HDF5)
recover16/__main__.py         commands and the night loop
data/sources.json             admission and ranking of every ICSI meeting (slides 4 and 31)
data/REPORT.md                all nights (slide 30): repeated vs unique hours, unique speakers, pairs, QC pass rate
data/programs/<source>/       <pid>.flac (exact played signal = ground truth), program.json (window, segments,
                              ICSI words, gains, crosstalk, sync markers)
data/NXX_<date>/              plan.json, night.log, probe-*/, episodes/<A1|B1|...>/{uma16-NN.wv, episode.json, qc.json,
                              features/*.h5}, manifest.json (WAV + H5 SHA-256), SUMMARY.md
```

Each episode holds one file per 5 minutes of capture (a 45-min episode: 9 full chunks and a short last one), each
with all 16 mics. `restore` (or `ffmpeg -i uma16-01.wv uma16-01.wav`, same samples) turns them back into WAV.

To align audio: `qc.json` → `content_start_frame` is the capture frame where content time 0 arrives.
`program.json` holds the speech segments, in content seconds.

## Known limits

- This PC sets `vm.panic_on_oom=1`, so a memory-hungry job **reboots the machine** (that is what ended the
  first night). Keep heavy jobs off between 01:00 and 09:00, or cap them with `systemd-run --user -p
  MemoryMax=…`. A capped job is only killed inside its own cgroup.
- After a reboot, the audio devices only open once someone logs in on the seat. For unattended resume, run
  `sudo usermod -aG audio $USER`.
- Each night captures about 21 GB of WAV (the deck's 14 nights: about 310 GB); kept as WavPack, it is about
  11 GB (14 nights: about 150 GB). A night needs about 31 GB free when it starts (the WAVs before they are
  archived, plus a 10 GB reserve): it stops cleanly when less than 10 GB is left. Other jobs on this PC share
  the disk (on 11-25 they left 8 GB free), so check `df -h /` before each night.
