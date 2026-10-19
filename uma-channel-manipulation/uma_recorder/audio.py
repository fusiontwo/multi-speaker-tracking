"""Bit-exact WAV splitting, signal meters and playback. No device configuration."""
import array
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave

from .common import CHANNELS, WIDTH, FRAME_BYTES, write_json

def channel_ids_or_all(channel_ids=None):
    ids = list(range(1, CHANNELS + 1)) if channel_ids is None else list(channel_ids)
    if not ids or any(type(ch) is not int or not 1 <= ch <= CHANNELS for ch in ids) or len(set(ids)) != len(ids):
        raise ValueError('채널 번호는 중복 없는 1..16 정수 목록이어야 합니다.')
    return ids


def mono_bytes(data, channel, channels=CHANNELS, width=WIDTH):
    """Deinterleave bytes without converting, scaling, or reordering samples."""
    stride = channels * width
    if len(data) % stride:
        raise ValueError('Incomplete PCM frame')
    result = bytearray(len(data) // channels)
    for byte in range(width):
        result[byte::width] = data[channel * width + byte::stride]
    return bytes(result)


def new_wav(stack, path, channels, rate, width=WIDTH):
    handle = stack.enter_context(path.open('xb'))
    writer = stack.enter_context(wave.open(handle, 'wb'))
    writer.setparams((channels, width, rate, 0, 'NONE', 'not compressed'))
    return writer


def dbfs(value):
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

    def report(self):
        rows = []
        for ch in range(CHANNELS):
            rows.append({'channel': ch + 1,
                         'rms_dbfs': dbfs(math.sqrt(self.squares[ch] / max(self.frames, 1)) / 2**31),
                         'peak_dbfs': dbfs(self.peaks[ch] / 2**31),
                         'loudest_100ms_rms_dbfs': dbfs(math.sqrt(self.loudest_window[ch]) / 2**31),
                         'near_clipped_samples': self.near_clip[ch]})
        return rows


def check_raw(reader):
    if (reader.getnchannels(), reader.getsampwidth(), reader.getcomptype()) != (CHANNELS, WIDTH, 'NONE'):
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


def recording_files(folder, rate, channel_ids=None):
    detail = f'{rate}Hz_PCM32'
    raw = folder / 'raw' / f'{folder.name}_raw_{CHANNELS}ch_{detail}.wav'
    channels = [folder / 'multi-array' / f'{folder.name}_channel_{ch:02d}_{detail}.wav'
                for ch in channel_ids_or_all(channel_ids)]
    return raw, channels


def split_and_measure(raw_path, folder, channel_ids=None):
    channel_ids = channel_ids_or_all(channel_ids)
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f'채널 폴더에 기존 파일이 있습니다: {folder}')
    with wave.open(str(raw_path), 'rb') as reader, ExitStack() as stack:
        check_raw(reader)
        files = [folder / path.name for path in recording_files(folder.parent, reader.getframerate(), channel_ids)[1]]
        meter = Levels(reader.getframerate())
        writers = {ch - 1: new_wav(stack, path, 1, reader.getframerate()) for ch, path in zip(channel_ids, files)}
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
        raise ValueError('선택한 채널 수와 모노 파일 수가 다릅니다.')
    digest = hashlib.sha256()
    frames = 0
    with wave.open(str(raw_path), 'rb') as raw, ExitStack() as stack:
        check_raw(raw)
        readers = [stack.enter_context(wave.open(str(p), 'rb')) for p in files]
        for reader in readers:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate(), reader.getnframes()) != (
                    1, WIDTH, raw.getframerate(), raw.getnframes()):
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
    return {'frames': frames, 'all_saved_channels_bit_exact': True,
            'verified_channel_ids': channel_ids,
            'all_16_channels_bit_exact': True if len(channel_ids) == CHANNELS else None,
            'raw_pcm_sha256': digest.hexdigest(),
            'capture_payload_sha256_matches': True if expected_hash is not None else None}


def save_report(folder, meta):
    lines = [f"Status: {meta['status']}", f"Folder: {folder}",
             f"16 channels, {meta['sample_rate']} Hz, PCM32, {meta['frames']} frames, {meta['duration_seconds']:.3f} seconds",
             'Software capture gain: 0 dB; no normalization / AGC / mixing / resampling.',
             'PCM32 stores all ALSA S32_LE bytes, including the device padding/low bits.',
             f"Saved mono channels (physical IDs): {meta['active_channels']}",
             f"Muted channels at start: {meta['muted_channels']}",
             f"Raw/mono exact sample verification: {meta['verification']['all_saved_channels_bit_exact']}",
             '', 'CH   RMS dBFS   Peak dBFS   Loudest 100ms RMS dBFS   Near clip samples']
    for row in meta['levels']:
        lines.append(f"{row['channel']:02d}   {show_db(row['rms_dbfs']):>8}   {show_db(row['peak_dbfs']):>9}   "
                     f"{show_db(row['loudest_100ms_rms_dbfs']):>23}   {row['near_clipped_samples']}")
    lines.extend(['', 'dBFS is a digital level, not acoustic dB SPL or a speech intelligibility score.',
                  'Audibility also depends on speech distance, room noise, output volume and speakers/headphones.',
                  '100ms windows are non-overlapping; the final incomplete window is excluded.'])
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
    meta.update(frames=verification['frames'], duration_seconds=verification['frames'] / meta['sample_rate'],
                levels=levels, verification=verification,
                files={'raw': str(raw_path.relative_to(folder)),
                       'channels': [str(p.relative_to(folder)) for p in files],
                       'multichannel': str(raw_path.relative_to(folder)),
                       'individual': [str(p.relative_to(folder)) for p in files],
                       'channel_ids': channel_ids,
                       'raw_channel_ids': list(range(1, CHANNELS + 1)),
                       'wav_count': len(channel_ids) + 1})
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
        rows.append({'channel': ch + 1,
                     'rms_dbfs': dbfs(math.sqrt(sum(v * v for v in samples) / max(frames, 1)) / 2**31),
                     'peak_dbfs': dbfs(max(map(abs, samples), default=0) / 2**31)})
    return {'frames': frames, 'channels': rows, 'scope': 'latest captured block'}


def prepare_playback(source, target, channel, start=0, seconds=None):
    """Duplicate one unmodified PCM channel to stereo for normal speakers."""
    with wave.open(str(source), 'rb') as reader, ExitStack() as stack:
        if not math.isfinite(start) or start < 0:
            raise ValueError('--start must be finite and nonnegative')
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError('--seconds must be finite and positive')
        width, channels = reader.getsampwidth(), reader.getnchannels()
        if width not in (2, 3, 4) or not 1 <= channel <= channels:
            raise ValueError('16/24/32-bit PCM WAV와 유효한 채널 번호가 필요합니다.')
        first = int(start * reader.getframerate())
        count = reader.getnframes() - first
        if seconds is not None:
            count = min(count, int(seconds * reader.getframerate()))
        if count <= 0:
            raise ValueError('선택한 구간에 오디오가 없습니다.')
        reader.setpos(first)
        writer = new_wav(stack, target, 2, reader.getframerate(), width) if target is not None else None
        frames = 0
        squares, peak = 0, 0
        while frames < count:
            data = reader.readframes(min(8192, count - frames))
            if not data:
                raise ValueError('Empty or truncated WAV')
            mono = mono_bytes(data, channel - 1, channels, width)
            for i in range(0, len(mono), width):
                value = int.from_bytes(mono[i:i + width], 'little', signed=True)
                squares += value * value
                peak = max(peak, abs(value))
            if writer is not None:
                stereo = bytearray(len(mono) * 2)
                for b in range(width):
                    stereo[b::width * 2] = mono[b::width]
                    stereo[b + width::width * 2] = mono[b::width]
                writer.writeframesraw(stereo)
            frames += len(mono) // width
        if frames != count:
            raise ValueError('Empty or truncated WAV')
        return {'file': str(source), 'channel': channel, 'sample_rate': reader.getframerate(),
                'frames': frames, 'duration_seconds': frames / reader.getframerate(),
                'start_seconds': first / reader.getframerate(), 'software_gain_db': 0,
                'rms_dbfs': dbfs(math.sqrt(squares / frames) / 2**(width * 8 - 1)),
                'peak_dbfs': dbfs(peak / 2**(width * 8 - 1))}


def playback_source(path):
    source = path.resolve()
    if source.is_dir():
        metadata = source / 'metadata.json'
        if metadata.exists():
            files = json.loads(metadata.read_text(encoding='utf-8')).get('files', {})
            if len(files.get('multichannel_parts', [])) > 1:
                raise ValueError('여러 원본 WAV가 있는 세션입니다. 재생할 WAV 파일을 직접 지정하세요.')
            raw = files.get('raw') or files.get('multichannel')
            if raw:
                return source / raw
        legacy = source / 'raw' / 'uma16_raw_16ch.wav'
        candidates = list((source / 'raw').glob('*_raw_16ch_*Hz_PCM*.wav'))
        if legacy.exists():
            return legacy
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError('세션에서 원본 WAV를 하나로 찾을 수 없습니다. WAV 경로를 직접 지정하세요.')
    return source


def playback_channel(path, requested=None):
    if requested is not None:
        return requested
    if path.is_dir() and (path / 'metadata.json').exists():
        meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        return channel_ids_or_all(meta.get('active_channels'))[0]
    return 1


def play(args):
    source = playback_source(args.path)
    channel = playback_channel(args.path, args.channel)
    if args.check:
        print(json.dumps(prepare_playback(source, None, channel, args.start, args.seconds),
                         ensure_ascii=False, indent=2))
        return 0
    with tempfile.TemporaryDirectory(prefix='uma16_play_') as tmp:
        preview = Path(tmp) / 'unity_stereo.wav'
        prepare_playback(source, preview, channel, args.start, args.seconds)
        print(f'CH{channel:02d} → 좌/우 동일 샘플 | 재생 게인 0 dB | 자동 증폭 없음', flush=True)
        print('스피커/헤드폰의 시스템 출력 볼륨은 현재 설정을 유지합니다.', flush=True)
        if shutil.which('pw-play'):
            command = ['pw-play', '--volume', '1.0', str(preview)]
        else:
            command = ['aplay', '-D', 'default', str(preview)]
        proc = subprocess.Popen(command, start_new_session=True)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return 130
