"""Raw ALSA capture and finalization using a frozen channel configuration."""

import hashlib
import math
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from .alsa import (
    apply_channels,
    check_stream,
    device_lock,
    find_card,
    mixer_snapshot,
    require_idle_device,
    require_same_mixer,
)
from .audio import block_levels, create_session_folder, finalize, new_wav, recording_files
from .common import CHANNELS, ENV, FRAME_BYTES, MAX_FRAMES, RATES, WIDTH, now, write_json
from .config import ChannelConfig


class CaptureCancelled(Exception):
    pass


def target_frames(args):
    """Validate recording options before creating files or changing the device."""
    if type(args.rate) is not int or args.rate not in RATES:
        raise ValueError(f'--rate must be one of {RATES}')
    if not math.isfinite(args.seconds) or args.seconds < 0:
        raise ValueError('--seconds must be finite and nonnegative (0 = until Ctrl+C)')
    if args.seconds > MAX_FRAMES / args.rate:
        raise ValueError(
            f'Single WAV limit: {MAX_FRAMES / args.rate:.1f} seconds. Choose a shorter duration.'
        )
    target = int(args.rate * args.seconds) if args.seconds else MAX_FRAMES
    if target < 1:
        raise ValueError('--seconds must include at least one audio frame')
    if type(args.countdown) is not int or not 0 <= args.countdown <= 60:
        raise ValueError('--countdown must be an integer between 0 and 60')
    return target


def _countdown(seconds, should_stop, folder, meta):  # Waiting before recording
    try:
        for remaining in range(seconds, -1, -1):
            if should_stop():
                raise CaptureCancelled('Recording cancelled before capture started.')
            if remaining:
                print(f'Starting in {remaining} seconds...', flush=True)
                time.sleep(1)
    except (CaptureCancelled, KeyboardInterrupt) as exc:
        meta.update(status='cancelled', ended_at=now())
        write_json(folder / 'metadata.json', meta)
        raise CaptureCancelled('Recording cancelled before capture started.') from exc


def _verify_capture_log(folder, returncode, interrupted, rate, frames, target):  # Check the result of arecord & log
    text = (folder / 'capture.log').read_text()
    if re.search(r'overrun|xrun|read error|input/output error', text, re.I):
        raise RuntimeError('ALSA input error. See capture.log.')
    if returncode != 0 and not interrupted:
        raise RuntimeError(f'arecord exit code {returncode}: {text[-1500:]}')
    if frames and not re.search(rf'^\s*rate\s*:\s*{rate}\s*$', text, re.M):
        raise RuntimeError('Cannot verify the requested ALSA capture sample rate.')
    if not interrupted and frames != target:
        raise RuntimeError(f'Frame count mismatch: {frames}/{target}')


def _capture(args, card, selection, target, progress=None, should_stop=lambda: False):
    # Record the sounds
    progress = progress or (lambda **kwargs: None)
    channel_ids = list(selection.active_channels)
    args.output.mkdir(parents=True, exist_ok=True)
    # 16-channel original + selected channel mono + 2 channel preview
    saved_frame_bytes = FRAME_BYTES + WIDTH * (len(channel_ids) + 2)
    needed = (target if args.seconds else args.rate * 10) * saved_frame_bytes
    if shutil.disk_usage(args.output).free < needed + 100 * 1024**2:
        raise RuntimeError('Insufficient disk space for raw and mono WAV files.')
    if should_stop():
        raise CaptureCancelled('Recording cancelled before applying input settings.')
    mixer_setup = apply_channels(card, channel_ids)  # Apply the channel configuration to the device
    before = mixer_setup['after']
    folder = create_session_folder(args.output, args.label)
    raw_path, _ = recording_files(folder, args.rate)
    command = [  # arecord command
        'arecord',
        '-D',  # ALSA device
        card['device'],
        '-t',
        'raw',  # PCM Binary format
        '-f',
        'S32_LE',  # Signed 32-bit
        '-c',
        '16',  # 16 channels
        '-r',  # sample rate
        str(args.rate),
        '-s',  # frames
        str(target),
        '--disable-resample',
        '--disable-channels',
        '--disable-format',
        '--disable-softvol',
        '--fatal-errors',
        '-v',
    ]
    meta = {  # Metadata of recordings
        'status': 'recording',
        'created_at': now(),
        'sample_rate': args.rate,
        'channels': CHANNELS,
        'sample_format': 'S32_LE',
        'wav_bits': 32,
        'software_gain_db': 0,
        'requested_seconds': args.seconds,
        'device': card,
        'mixer_before': before,
        'active_channels': channel_ids,
        'muted_channels': [ch for ch in range(1, CHANNELS + 1) if ch not in channel_ids],
        'channel_selection_source': 'CHANNEL_ENABLED snapshot; applied and verified before capture',
        'channel_config': selection.snapshot(),
        'mixer_before_apply': mixer_setup['before'],
        'mixer_checks': 'before countdown, immediately before capture, after capture; not continuous',
        'arecord_command': command,
        'error': None,
    }
    write_json(folder / 'metadata.json', meta)
    progress(
        phase='starting',
        folder=str(folder),
        sample_rate=args.rate,
        device=card,
        frames=0,
        duration_seconds=0,
        software_gain_db=0,
        active_channels=channel_ids,
        muted_channels=meta['muted_channels'],
    )
    print(
        f'Session folder: {folder}\n{card["device"]} | {args.rate} Hz | 16ch | gain 0 dB',
        flush=True,
    )
    print(f'Saved mono channels: {channel_ids} | raw: all 16 channels', flush=True)
    _countdown(args.countdown, should_stop, folder, meta)
    frames, last_update = 0, 0
    digest = hashlib.sha256()
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True  # Stop flag

    handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    proc = None
    try:
        meta['mixer_at_capture_start'] = mixer_snapshot(card)
        require_same_mixer(before, meta['mixer_at_capture_start'])
        with ExitStack() as stack:
            writer = new_wav(stack, raw_path, CHANNELS, args.rate)  # standard output
            log = stack.enter_context((folder / 'capture.log').open('w'))  # standard error
            proc = subprocess.Popen(  # Open original wav and log files & Execute arecord
                command, stdout=subprocess.PIPE, stderr=log, env=ENV, start_new_session=True
            )
            stack.callback(proc.stdout.close)
            selector = stack.enter_context(selectors.DefaultSelector())
            selector.register(proc.stdout, selectors.EVENT_READ)
            pending = b''
            last_data = time.monotonic()
            stop_sent = None
            meta['started_at'] = now()
            print('Recording started. Press Ctrl+C to stop.', flush=True)
            while True:
                interrupted = interrupted or should_stop()  # stop request
                if interrupted and stop_sent is None:
                    proc.send_signal(signal.SIGINT)
                    stop_sent = time.monotonic()
                if time.monotonic() - last_data > 5:
                    raise RuntimeError('No input data for 5 seconds. Check the USB connection.')
                if stop_sent is not None and time.monotonic() - stop_sent > 3:
                    raise RuntimeError('The recording process did not respond to the stop request.')
                if not selector.select(timeout=0.1):
                    continue
                # Maximum read size for arecord is 65536 bytes; 16 channels * 4 bytes * 1024 frames
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    break
                last_data = time.monotonic()
                if frames == 0:
                    hw = Path(f'/proc/asound/card{card["index"]}/pcm0c/sub0/hw_params').read_text()
                    meta['active_hw_params'] = hw
                    # Short takes may close early; capture.log also verifies the rate.
                    if hw.strip() != 'closed' and not all(
                        t in hw for t in ('format: S32_LE', 'channels: 16', f'rate: {args.rate} (')
                    ):
                        raise RuntimeError(f'Actual input format differs from the request:\n{hw}')
                pending += data
                length = len(pending) // FRAME_BYTES * FRAME_BYTES
                block, pending = pending[:length], pending[length:]
                writer.writeframesraw(block)
                digest.update(block)
                frames += length // FRAME_BYTES
                if frames == length // FRAME_BYTES and frames:
                    progress(phase='recording', frames=frames, duration_seconds=frames / args.rate)
                if frames - last_update >= args.rate:
                    print(f'  {frames / args.rate:.1f} seconds captured', flush=True)
                    last_update = frames
                    progress(
                        phase='recording',
                        frames=frames,
                        duration_seconds=frames / args.rate,
                        input_level=block_levels(block),
                    )
                    if (
                        shutil.disk_usage(folder).free
                        < frames * WIDTH * (len(channel_ids) + 2) + 100 * 1024**2
                    ):
                        raise RuntimeError(
                            'Recording stopped: insufficient space for mono WAV files.'
                        )
            result = proc.wait(timeout=3)
            meta['arecord_returncode'] = result
            if pending:
                raise RuntimeError('Input ended with an incomplete PCM frame.')
            log.flush()
            _verify_capture_log(folder, result, interrupted, args.rate, frames, target)
            if interrupted:
                meta['status'] = 'stopped' if frames else 'cancelled'
            else:
                meta['status'] = 'complete' if args.seconds else 'wav_size_limit'
    except Exception as exc:
        meta.update(status='error', error=str(exc))
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        meta['ended_at'] = now()
        try:
            meta['mixer_after'] = mixer_snapshot(card)
            require_same_mixer(before, meta['mixer_after'])
        except Exception as exc:
            meta.update(
                status='error',
                error=f'{meta.get("error") or ""}\nInput settings verification failed at shutdown: {exc}'.strip(),
            )
        write_json(folder / 'metadata.json', meta)
    if frames:
        progress(phase='finalizing', frames=frames, duration_seconds=frames / args.rate)
        print('Capture finished. Splitting channels and verifying every sample...', flush=True)
        try:
            finalize(folder, raw_path, meta, digest.hexdigest())
        except Exception as exc:
            meta.update(status='error', error=f'File splitting or verification failed: {exc}')
            write_json(folder / 'metadata.json', meta)
            raise
    if meta['status'] == 'error':
        raise RuntimeError(f'{meta["error"]}\nDiagnostic files: {folder}')
    if meta['status'] == 'wav_size_limit':
        print('Recording stopped at the single RIFF WAV size limit.', flush=True)
    if frames:
        print(
            f'Saved: 1 raw WAV + {len(channel_ids)} mono WAVs + 1 stereo preview\n'
            f'Play: umaplay "{folder}"\n'
            f'Open in VS Code or your audio player: {folder / meta["files"]["playback_preview"]}',
            flush=True,
        )
    else:
        print('Recording cancelled before capture started.', flush=True)
    return 0


def capture(args, progress=None, should_stop=lambda: False):  # Entry point for the capture command: validate options, apply channels, and record
    target = target_frames(args)  # Calculate target frames
    selection = ChannelConfig.from_snapshot(args.channel_config)  # Channel snapshot
    card = find_card(args.card)  # UMA16
    check_stream(card, args.rate)  # record format
    with device_lock(card):
        require_idle_device(card)
        return _capture(args, card, selection, target, progress, should_stop)
