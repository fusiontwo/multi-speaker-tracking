# UMA16 channel recorder

Edit the per-channel `True` / `False` values in [config.py](config.py), then run
`umastart`. The recorder applies the microphone switches and 0 dB input gain,
records raw audio, saves the selected mono channels, and verifies every sample.
QasHCtl is not required.

This directory is self-contained. It uses Python's standard library and ALSA
utilities, with no imports or runtime dependency on `uma-16-ubuntu`.

## Setup

Requires Ubuntu, Python 3.10 or later, and `alsa-utils`.

```bash
sudo apt install python3 alsa-utils
cd /path/to/uma-channel-manipulation
bash install_commands.sh
```

The installer creates five links in `~/.local/bin` and refuses to overwrite an
unrelated file. Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile
if needed. Commands also work directly as `./umastart`, without installation.
The wrappers use `/usr/bin/python3` and resolve their own project directory.

## Daily use

```bash
umadevices                        # Show configured and actual device settings.
umastart                          # Apply config.py and start background capture.
umastatus                         # Show channels, output path, and input levels.
umastop                           # Stop, save, and wait for sample verification.
umaplay "/path/to/session"         # Hear all enabled channels as a stereo mean.
```

`umaplay` accepts a session directory or its raw WAV path. By default, it reads
the recorded channel selection and averages all enabled microphones to stereo.
Use `--channel N` to hear one physical channel with its samples unchanged.
A 16-channel WAV without matching session metadata uses all 16 channels.
An individual mono WAV plays directly. `--start`, `--seconds`, and `--check` work
for both the mix and a selected channel. Check output lists `channel_ids` and
`mixing` for a mix, or `channel` for a single input.

After stopping, open the WAV in the session's `playback/` directory in VS Code
or Ubuntu's audio player. This stereo listening preview is saved automatically.
It averages the enabled microphones and copies that mix to left and right. The
16-channel raw and individual mono recordings retain their original samples.

The former `arrdevices`, `arrstart`, `arrstatus`, `arrstop`, and `arrplay` commands
correspond to these five `uma` commands. Their processes and state are separate.

The default is 16 kHz, 16-channel raw, PCM32. `umastart` reports success after
receiving and saving input. Recording continues after the terminal closes.
`umastop` waits for finalization. Applied device settings remain until changed
by the next start or another application.

## Physical channel numbers

Channel IDs **1-16 match the microphone diagram**. The default enabled channels
are **3, 5, 12, and 14**.

```text
  8 --- 7 --- 10 --- 9
  |     |      |     |
  6 --- 5 --- 12 --- 11
  |     |      |     |
  4 --- 3 --- 14 --- 13
  |     |      |     |
  2 --- 1 --- 16 --- 15
```

Keep all 16 entries in `CHANNEL_ENABLED`. Use literal `True` or `False`; at least
one channel must be enabled. Missing or duplicate IDs, numeric flags, and string
flags are rejected before recording starts. The configuration is parsed as data;
Python statements are not executed.

Settings are frozen at startup. Edits made while recording apply to the next
session. Each session stores the source, its SHA-256, and all channel flags.
`umastop`, `umastatus`, and playback do not load the current configuration.
`umadevices` only reads settings; `start` and `record` apply them.

## Options

```bash
umastart --label meeting
umastart --seconds 30
umastart --rate 48000
umastart UMA16v2                   # Select a card ID or number from umadevices.
umastart --card UMA16v2            # --device is an alias for --card.
umastart --output /path/to/recordings
umastart --config /path/to/channels.py
umastatus --json
umaplay "/path/to/session" --channel 12
umaplay "/path/to/session" --start 3 --seconds 5
umaplay "/path/to/session" --check  # Inspect audio without playing it.
```

The default config is this project's `config.py`, regardless of the working
directory. Relative `--config` and `--output` paths use the calling directory.
Supported rates are 8000, 11025, 12000, 16000, 32000, 44100, and 48000 Hz; startup
also checks the selected device's advertised rates. `--seconds 0` records until
stopped or until the single RIFF WAV limit: about 69.9 minutes at 16 kHz or
23.3 minutes at 48 kHz. The raw stream always has 16 channels.

## Saved files and verification

The default output is `~/MeetingRecordings_yereum/recordings/`. Each session gets
a new timestamped directory; collisions receive a suffix without overwriting
existing recordings. With the default selection, a session contains:

```text
20261019_160000_meeting/
  raw/
    20261019_160000_meeting_raw_16ch_16000Hz_PCM32.wav
  multi-array/
    20261019_160000_meeting_channel_03_16000Hz_PCM32.wav
    20261019_160000_meeting_channel_05_16000Hz_PCM32.wav
    20261019_160000_meeting_channel_12_16000Hz_PCM32.wav
    20261019_160000_meeting_channel_14_16000Hz_PCM32.wav
  playback/
    20261019_160000_meeting_stereo_preview_16000Hz_PCM32.wav
  metadata.json
  report.txt
  capture.log
```

Raw WAV preserves all 16 channels delivered by the device, including muted input
samples. Mono filenames retain the physical IDs; they are not renumbered.
Splitting copies sample bytes without amplification, normalization, AGC, mixing,
or resampling. Finalization compares the captured PCM hash against raw WAV and
every mono sample against its raw channel. Metadata records the configuration,
channel IDs, levels, and mixer settings before and after capture.

The stereo preview is a separate listening mix, not an original measurement
channel. It uses the arithmetic mean of the enabled channels, rounds down to
integer PCM32, and retains the original sample rate and duration. Both speakers
receive the same mix. There is no additional normalization, AGC, or resampling.
The average cannot exceed the PCM32 range, although phase cancellation between
microphones can make it quieter. Every preview sample is checked against the
expected mix, and its source channels and hashes are recorded in `metadata.json`.
Use the raw/mono recordings for analysis or `umaplay --channel N` to hear a single
microphone without mixing.

Ordinary media players may reject the 16-channel raw WAV because they cannot
map the independent microphone channels to a speaker layout. Open the stereo
preview for ordinary playback; the raw file remains 16-channel PCM32. To add a
preview to an older completed session, run:

```bash
/usr/bin/python3 uma.py preview "/path/to/session"
```

This verifies the originals first and does not overwrite any WAV. Repeating the
command verifies and reuses an existing matching preview.

From this project directory:

```bash
/usr/bin/python3 uma.py verify "/path/to/session"
/usr/bin/python3 uma.py record --seconds 10
/usr/bin/python3 uma.py record --seconds 0  # Stop with Ctrl+C or umastop.
/usr/bin/python3 -m uma_recorder start
```

## Errors and concurrency

A second start is rejected before mixer settings change. Copies of this project
share a per-user device lock. If another application already has capture open,
startup stops before changing switches. Avoid starting this recorder and another
recording application simultaneously; other applications do not share its lock.

Failed mixer setup restores and reads back the previous switches and volumes.
Mixer settings are checked before the countdown, immediately before capture, and
after capture. Changes detected at those checkpoints mark the session as an
error while preserving received audio. Mixer changes are not monitored continuously.

Use `umastatus` for status, `.uma/recorder_process.log` for startup errors, and the
session's `metadata.json` and `capture.log` for capture errors. Runtime state and
local validation artifacts stay in the ignored `.uma/` directory.

If startup failed before a session folder was created, `umastop` reports that no
recording is active, shows the previous startup failure and its log path, and
returns successfully. That message describes the previous attempt; it does not
check current device availability. The failure remains visible in `umastatus`.
An unexpected recorder exit, an error in a session with an output folder, or a
failure while `umastop` waits for the active worker still returns an error.

## Code and checks

| File | Responsibility |
|---|---|
| `config.py` | User-editable channel flags |
| `uma.py`, `uma_recorder/cli.py` | Command parsing and dispatch |
| `uma_recorder/config.py` | Literal configuration validation and snapshots |
| `uma_recorder/alsa.py` | Discovery, device exclusion, mixer setup and rollback |
| `uma_recorder/capture.py` | Capture stream and session finalization |
| `uma_recorder/audio.py` | WAV splitting, levels, reports, and verification |
| `uma_recorder/playback.py` | Channel selection and unity-gain playback |
| `uma_recorder/preview.py` | Separate stereo listening mixes and sample verification |
| `uma_recorder/control.py` | Background lifecycle, state, and stop requests |
| `uma_recorder/common.py` | Shared constants, channel validation, and atomic JSON |
| `tests/` | Hardware-independent regression tests |

```bash
/usr/bin/python3 -m unittest discover -s tests -v
```

Optional development checks use Ruff with the settings in `pyproject.toml`:
`ruff check .` and `ruff format --check .`. Ruff is not a runtime dependency.

Tests cover exact sample preservation, physical channel boundaries, invalid
settings, frozen configuration, process locks, capture failures, mixer rollback,
and malformed session metadata. Device checks additionally exercise the installed
commands, selected channel filenames, raw/mono hashes, and playback inspection.

On 2026-10-19, live UMA16v2 checks passed for channels 1 and 16 at 16 kHz and
channels 3, 5, 12, and 14 at 16 kHz and 48 kHz. These were short recordings of
0.5-0.75 seconds. The checks also covered a standalone copy, edits during capture,
duplicate starts, and commands launched from `/tmp`. Local results are in
`.uma/cleanup-validation/results.json`.
