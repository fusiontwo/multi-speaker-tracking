"""Bit-exact WAV splitting, signal meters and playback. No device configuration."""

import array
import hashlib
import json
import math
import re
import sys
import wave
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from .common import CHANNELS, FRAME_BYTES, WIDTH, channel_ids_or_all, write_json
from .preview import verify_preview, write_preview


def mono_bytes(data, channel, channels=CHANNELS, width=WIDTH):  # Selecting one channel from multi-channel
    """Deinterleave bytes without converting, scaling, or reordering samples."""
    if (
        type(channels) is not int
        or channels < 1
        or type(width) is not int
        or width < 1
        or type(channel) is not int
        or not 0 <= channel < channels
    ):
        raise ValueError('Expected positive PCM dimensions and a valid zero-based channel index')
    stride = channels * width
    if len(data) % stride:
        raise ValueError('Incomplete PCM frame')
    result = bytearray(len(data) // channels)  # Space for storing data
    for byte in range(width):  # Copy bytes of selected channel
        result[byte::width] = data[channel * width + byte :: stride]
    return bytes(result)


def new_wav(stack, path, channels, rate, width=WIDTH): # Prepare new audio data
    handle = stack.enter_context(path.open('xb'))
    writer = stack.enter_context(wave.open(handle, 'wb'))
    writer.setparams((channels, width, rate, 0, 'NONE', 'not compressed'))
    return writer


def dbfs(value):  # decibels relative to full scale
    return 20 * math.log10(value) if value else None


def show_db(value):
    return '-inf' if value is None else f'{value:.2f}'


class Levels:
    def __init__(self, rate):
        self.frames = 0
        self.squares = [0] * CHANNELS
        self.peaks = [0] * CHANNELS
        self.near_clip = [0] * CHANNELS
        self.loudest_window = [0.0] * CHANNELS
        self.window = max(1, rate // 10)
        self.window_count = [0] * CHANNELS
        self.window_squares = [0] * CHANNELS

    def add(self, channel, data):
        samples = array.array('i')
        if samples.itemsize != WIDTH:
            raise RuntimeError('32-bit C int required')
        samples.frombytes(data)
        if sys.byteorder != 'little':
            samples.byteswap()
        if channel == 0:
            self.frames += len(samples)
        squares = 0
        peak = 0
        near = 0
        count = self.window_count[channel]
        window_sum = self.window_squares[channel]
        for value in samples:
            square = value * value
            squares += square
            peak = max(peak, abs(value))
            near += abs(value) >= 0.999 * 2**31
            count += 1
            window_sum += square
            if count == self.window:
                self.loudest_window[channel] = max(self.loudest_window[channel], window_sum / count)
                count, window_sum = 0, 0
        self.window_count[channel], self.window_squares[channel] = count, window_sum
        self.squares[channel] += squares
        self.peaks[channel] = max(self.peaks[channel], peak)
        self.near_clip[channel] += near

    def report(self):  # Statistics of per channel result
        rows = []
        for ch in range(CHANNELS):
            rows.append(
                {
                    'channel': ch + 1,
                    'rms_dbfs': dbfs(math.sqrt(self.squares[ch] / max(self.frames, 1)) / 2**31),
                    'peak_dbfs': dbfs(self.peaks[ch] / 2**31),
                    'loudest_100ms_rms_dbfs': dbfs(math.sqrt(self.loudest_window[ch]) / 2**31),
                    'near_clipped_samples': self.near_clip[ch],
                }
            )
        return rows


def check_raw(reader):
    if (reader.getnchannels(), reader.getsampwidth(), reader.getcomptype()) != (
        CHANNELS,  # Number of channels
        WIDTH,  # Byte
        'NONE',  # Compression Method
    ):
        raise ValueError('Expected a 16-channel PCM32 WAV produced by this recorder')


def create_session_folder(output, label=''):
    """Match the Windows layout; never reuse an existing session directory."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    label = re.sub(r'[^\w.-]', '_', label)[:60]
    name = timestamp + ('_' + label if label else '')
    sequence = 1
    while True:
        suffix = '' if sequence == 1 else f'_{sequence:02d}'
        folder = output.resolve() / (name + suffix)
        try:
            folder.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            sequence += 1
    (folder / 'raw').mkdir()
    (folder / 'multi-array').mkdir()
    return folder


def recording_files(folder, rate, channel_ids=None):  # record raw & multi-array files
    detail = f'{rate}Hz_PCM32'
    raw = folder / 'raw' / f'{folder.name}_raw_{CHANNELS}ch_{detail}.wav'
    channels = [
        folder / 'multi-array' / f'{folder.name}_channel_{ch:02d}_{detail}.wav'
        for ch in channel_ids_or_all(channel_ids)
    ]
    return raw, channels


def split_and_measure(raw_path, folder, channel_ids=None):
    channel_ids = channel_ids_or_all(channel_ids)
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f'Channel directory is not empty: {folder}')
    with wave.open(str(raw_path), 'rb') as reader, ExitStack() as stack:
        check_raw(reader)
        files = [  # Mono wav file path
            folder / path.name
            for path in recording_files(folder.parent, reader.getframerate(), channel_ids)[1]
        ]
        meter = Levels(reader.getframerate())
        writers = {
            ch - 1: new_wav(stack, path, 1, reader.getframerate())
            for ch, path in zip(channel_ids, files)
        }
        while data := reader.readframes(8192):
            # Measure all raw channels for diagnosis, but only write selected ones.
            for ch in range(CHANNELS):
                mono = mono_bytes(data, ch)
                if ch in writers:
                    writers[ch].writeframesraw(mono)
                meter.add(ch, mono)
        if meter.frames != reader.getnframes():
            raise ValueError('Truncated raw WAV')
    return files, meter.report()


def verify_files(raw_path, files, expected_hash=None, channel_ids=None):
    """Read saved files back; compare every mono sample with its raw channel."""
    channel_ids = channel_ids_or_all(channel_ids)
    if len(files) != len(channel_ids):
        raise ValueError('Selected channel count does not match mono file count.')
    digest = hashlib.sha256()  # Hash
    frames = 0  # Cumulative frame count
    with wave.open(str(raw_path), 'rb') as raw, ExitStack() as stack:
        check_raw(raw)
        readers = [stack.enter_context(wave.open(str(p), 'rb')) for p in files]
        for reader in readers:  # Check the format and length of Mono files
            if (
                reader.getnchannels(),
                reader.getsampwidth(),
                reader.getframerate(),
                reader.getnframes(),
            ) != (1, WIDTH, raw.getframerate(), raw.getnframes()):
                raise ValueError('Mono WAV header/length mismatch')
        while data := raw.readframes(8192):
            digest.update(data)
            count = len(data) // FRAME_BYTES
            frames += count
            for ch, reader in zip(channel_ids, readers):
                if reader.readframes(count) != mono_bytes(data, ch - 1):
                    raise ValueError(f'CH{ch:02d}: raw/mono sample mismatch')
        if frames != raw.getnframes() or frames == 0:
            raise ValueError('Empty or truncated raw WAV')
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise ValueError('Captured PCM / saved WAV payload SHA-256 mismatch')
    return {
        'frames': frames,
        'all_saved_channels_bit_exact': True,
        'verified_channel_ids': channel_ids,
        'all_16_channels_bit_exact': True if len(channel_ids) == CHANNELS else None,
        'raw_pcm_sha256': digest.hexdigest(),
        'capture_payload_sha256_matches': True if expected_hash is not None else None,
    }


def read_session_metadata(folder):
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    if not isinstance(meta, dict):
        raise ValueError('Incomplete session metadata: expected a JSON object.')
    return meta


def verify_session(folder):
    """Validate session metadata, then verify saved samples and the capture hash."""
    folder = Path(folder).expanduser().resolve()
    try:
        meta = read_session_metadata(folder)
        manifest = meta['files']
        channel_ids = manifest['channel_ids']
        raw_name = manifest['raw']
        mono_names = manifest['channels']
        expected_hash = meta['verification']['raw_pcm_sha256']
    except (KeyError, TypeError) as exc:
        raise ValueError(
            'Incomplete session metadata: files and verification are required.'
        ) from exc
    if not isinstance(channel_ids, list) or channel_ids != meta.get('active_channels'):
        raise ValueError('Saved channel IDs do not match the session selection.')
    channel_ids_or_all(channel_ids)
    if not isinstance(expected_hash, str) or re.fullmatch(r'[0-9a-f]{64}', expected_hash) is None:
        raise ValueError('Session metadata must include the captured PCM SHA-256.')
    if (
        not isinstance(raw_name, str)
        or not raw_name
        or not isinstance(mono_names, list)
        or any(not isinstance(name, str) or not name for name in mono_names)
    ):
        raise ValueError('Session metadata contains invalid WAV paths.')
    paths = [folder / raw_name, *(folder / name for name in mono_names)]
    if any(not path.resolve().is_relative_to(folder) for path in paths):
        raise ValueError('Session WAV paths must stay inside the session directory.')
    # Raw wav file & List of Mono wave files
    result = verify_files(paths[0], paths[1:], expected_hash, channel_ids)
    if result['frames'] != meta.get('frames'):
        raise ValueError('Saved WAV frame count does not match session metadata.')
    with wave.open(str(paths[0]), 'rb') as reader:
        if reader.getframerate() != meta.get('sample_rate'):
            raise ValueError('Saved WAV sample rate does not match session metadata.')
    if 'playback_preview' in manifest:
        name = manifest['playback_preview']
        if (
            not isinstance(name, str)
            or not name
            or not (folder / name).resolve().is_relative_to(folder)
        ):
            raise ValueError('Playback preview path must stay inside the session directory.')
        checked = verify_preview(paths[0], folder / name, channel_ids)
        if checked != meta.get('playback_preview') or checked['source_pcm_sha256'] != expected_hash:
            raise ValueError('Playback preview metadata or source hash mismatch.')
        result['playback_preview_matches_mix'] = True
    return result


def add_playback_preview(folder, raw_path, meta):
    """Attach a verified listening mix to a finalized session's manifest."""
    channel_ids = channel_ids_or_all(meta.get('active_channels'))
    target = (
        folder
        / 'playback'
        / f'{folder.name}_stereo_preview_{meta["sample_rate"]}Hz_PCM32.wav'
    )
    info = write_preview(raw_path, target, channel_ids)
    if info['source_pcm_sha256'] != meta['verification']['raw_pcm_sha256']:
        raise ValueError('Playback preview source differs from the verified raw recording.')
    meta['playback_preview'] = info
    meta['files']['playback_preview'] = str(target.relative_to(folder))
    meta['files']['wav_count'] = len(channel_ids) + 2
    return target


def preview_session(folder):
    """Add a listening WAV to an existing session without changing its originals."""
    folder = Path(folder).expanduser().resolve()
    verify_session(folder)
    meta = read_session_metadata(folder)
    if meta.get('status') in ('recording', 'starting', 'finalizing'):
        raise ValueError('Finish recording before creating a playback preview.')
    target = add_playback_preview(folder, folder / meta['files']['raw'], meta)
    save_report(folder, meta)
    return target


def save_report(folder, meta):
    lines = [
        f'Status: {meta["status"]}',
        f'Folder: {folder}',
        f'16 channels, {meta["sample_rate"]} Hz, PCM32, {meta["frames"]} frames, {meta["duration_seconds"]:.3f} seconds',
        'Software capture gain: 0 dB; no normalization / AGC / mixing / resampling.',
        'PCM32 stores all ALSA S32_LE bytes, including the device padding/low bits.',
        f'Saved mono channels (physical IDs): {meta["active_channels"]}',
        f'Muted channels at start: {meta["muted_channels"]}',
        f'Raw/mono exact sample verification: {meta["verification"]["all_saved_channels_bit_exact"]}',
    ]
    if meta.get('playback_preview'):
        lines.extend(
            [
                'Playback preview: ' + str(folder / meta['files']['playback_preview']),
                f'Preview only: mean of channels {meta["playback_preview"]["channel_ids"]}, '
                'copied to left/right; PCM32 at the original sample rate.',
                'The preview is a listening mix; use raw/mono files for original samples.',
            ]
        )
    lines.extend(['', 'CH   RMS dBFS   Peak dBFS   Loudest 100ms RMS dBFS   Near clip samples'])
    for row in meta['levels']:
        lines.append(
            f'{row["channel"]:02d}   {show_db(row["rms_dbfs"]):>8}   {show_db(row["peak_dbfs"]):>9}   '
            f'{show_db(row["loudest_100ms_rms_dbfs"]):>23}   {row["near_clipped_samples"]}'
        )
    lines.extend(
        [
            '',
            'dBFS is a digital level, not acoustic dB SPL or a speech intelligibility score.',
            'Audibility also depends on speech distance, room noise, output volume and speakers/headphones.',
            '100ms windows are non-overlapping; the final incomplete window is excluded.',
        ]
    )
    if meta.get('error'):
        lines.append('ERROR: ' + meta['error'])
    (folder / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(folder / 'metadata.json', meta)
    print('\n'.join(lines), flush=True)


def finalize(folder, raw_path, meta, capture_hash=None):
    channel_ids = channel_ids_or_all(meta.get('active_channels'))
    meta['active_channels'] = channel_ids
    meta['muted_channels'] = [ch for ch in range(1, CHANNELS + 1) if ch not in channel_ids]
    files, levels = split_and_measure(raw_path, folder / 'multi-array', channel_ids)
    verification = verify_files(raw_path, files, capture_hash, channel_ids)
    for row in levels:
        row['enabled_at_start'] = row['channel'] in channel_ids
    meta.update(
        frames=verification['frames'],
        duration_seconds=verification['frames'] / meta['sample_rate'],
        levels=levels,
        verification=verification,
        files={
            'raw': str(raw_path.relative_to(folder)),
            'channels': [str(p.relative_to(folder)) for p in files],
            'multichannel': str(raw_path.relative_to(folder)),
            'individual': [str(p.relative_to(folder)) for p in files],
            'channel_ids': channel_ids,
            'raw_channel_ids': list(range(1, CHANNELS + 1)),
            'wav_count': len(channel_ids) + 1,
        },
    )
    add_playback_preview(folder, raw_path, meta)
    save_report(folder, meta)


def block_levels(data):
    """Diagnostic only: measure the latest saved block without modifying it."""
    values = array.array('i')
    values.frombytes(data)
    if sys.byteorder != 'little':
        values.byteswap()
    frames = len(values) // CHANNELS
    rows = []
    for ch in range(CHANNELS):
        samples = values[ch::CHANNELS]
        rows.append(
            {
                'channel': ch + 1,
                'rms_dbfs': dbfs(math.sqrt(sum(v * v for v in samples) / max(frames, 1)) / 2**31),
                'peak_dbfs': dbfs(max(map(abs, samples), default=0) / 2**31),
            }
        )
    return {'frames': frames, 'channels': rows, 'scope': 'latest captured block'}
