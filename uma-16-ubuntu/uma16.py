#!/usr/bin/env python3
"""Ubuntu UMA16 recorder: ALSA S32_LE bytes -> raw WAV + enabled mono channels.

Only Python's standard library and alsa-utils are required. No gain, AGC,
normalization, channel mixing, resampling, or floating-point audio conversion.
"""
from __future__ import annotations

import argparse
import array
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import wave

ROOT = Path(__file__).resolve().parent
RECORDINGS = Path.home() / 'MeetingRecordings_yereum' / 'recordings'
CHANNELS = 16
WIDTH = 4
FRAME_BYTES = CHANNELS * WIDTH
MAX_FRAMES = (2**32 - 4096) // FRAME_BYTES
RATES = (8000, 11025, 12000, 16000, 32000, 44100, 48000)
ENV = dict(os.environ, LC_ALL="C")


def now():
    return datetime.now().astimezone().isoformat()


def write_json(path, data):
    # Status readers must never observe a partially written JSON document.
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.',
                                     suffix='.tmp', encoding='utf-8', delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def run_text(command):
    result = subprocess.run(command, capture_output=True, text=True, env=ENV, timeout=10)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Command failed: {command}")
    return result.stdout


def list_cards():
    cards = []
    for path in sorted(Path('/proc/asound').glob('card[0-9]*')):
        card_id = (path / 'id').read_text().strip()
        stream_path = path / 'stream0'
        stream = stream_path.read_text() if stream_path.exists() else ''
        if 'uma16' in re.sub(r'[^a-z0-9]', '', card_id.lower()):
            cards.append({'index': int(path.name[4:]), 'id': card_id, 'stream': stream})
    for card in cards:
        card['device'] = f"hw:CARD={card['id']},DEV=0"
    return cards


def find_card(requested=None):
    cards = list_cards()
    selected = [c for c in cards if requested is None or str(requested) in (c['id'], str(c['index']))]
    if len(selected) != 1:
        raise RuntimeError(f"UMA16 장치를 하나로 선택할 수 없습니다: {[c['id'] for c in cards]}. USB 연결과 --card를 확인하세요.")
    return selected[0]


def check_stream(card, rate):
    capture = card['stream'].partition('Capture:')[2]
    if not re.search(r'Format: S32_LE\s+Channels: 16\b', capture):
        raise RuntimeError('UMA16의 16채널 S32_LE 입력을 확인할 수 없습니다.')
    rates = re.search(r'Rates: ([\d, ]+)', capture)
    if not rates or rate not in [int(v) for v in rates[1].split(',')]:
        raise RuntimeError(f'장치가 {rate} Hz 입력을 지원하지 않습니다.')


def mixer_snapshot(card):
    """Read master and all 16 channel controls, including muted ones.

    Keep the ALSA channel order; no signal-level threshold determines selection.
    This function only reads settings. Validation is separate so that a changed
    or invalid end state can still be saved in the session metadata.
    """
    result = {}
    for control, count in (('Mic,0', 16), ('Mic,1', 1)):
        text = run_text(['amixer', '-c', card['id'], 'sget', control])
        values = re.findall(r'\[(-?\d+(?:\.\d+)?)dB\]\s+\[(on|off)\]', text)
        result[control] = {'text': text, 'db': [float(v[0]) for v in values],
                           'enabled': [v[1] == 'on' for v in values]}
        if len(values) != count:
            raise RuntimeError(f'{control}: 입력 설정 {count}개를 읽을 수 없습니다. 현재 설정:\n{text}')
    return result


def active_channels(snapshot):
    """Validate recording conditions and return enabled physical IDs (1..16)."""
    if not snapshot['Mic,1']['enabled'][0]:
        raise RuntimeError('마스터 입력이 꺼져 있습니다. QasHctl의 Mic Capture Switch, 1을 켜세요.')
    channels = [ch + 1 for ch, enabled in enumerate(snapshot['Mic,0']['enabled']) if enabled]
    if not channels:
        raise RuntimeError('켜진 마이크가 없습니다. QasHctl의 Mic Capture Switch, 0에서 하나 이상 켜세요.')
    if snapshot['Mic,1']['db'][0] != 0 or any(snapshot['Mic,0']['db'][ch - 1] != 0 for ch in channels):
        raise RuntimeError('켜진 채널과 마스터의 입력 음량은 0 dB여야 합니다. '
                           'QasHctl의 Mic Capture Volume에서 해당 음량을 0 dB로 설정하세요.')
    return channels


def require_same_mixer(before, after):
    for control in ('Mic,0', 'Mic,1'):
        if any(before[control][field] != after[control][field] for field in ('db', 'enabled')):
            raise RuntimeError('녹음 준비 또는 녹음 중 입력 스위치/음량이 변경됐습니다. '
                               '설정 변경은 녹음 전에 완료하세요. raw와 시작 시 선택 채널을 보존합니다.')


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


class CaptureCancelled(Exception):
    pass


def capture(args, progress=None, should_stop=lambda: False):
    progress = progress or (lambda **kwargs: None)
    if not math.isfinite(args.seconds) or args.seconds < 0:
        raise ValueError('--seconds must be finite and nonnegative (0 = until Ctrl+C)')
    target = int(args.rate * args.seconds) if args.seconds else MAX_FRAMES
    if not 1 <= target <= MAX_FRAMES:
        raise ValueError(f'단일 WAV 한도: 최대 {MAX_FRAMES / args.rate:.1f}초. 더 짧게 녹음하세요.')
    if not 0 <= args.countdown <= 60:
        raise ValueError('--countdown must be between 0 and 60')
    card = find_card(args.card)
    check_stream(card, args.rate)
    before = mixer_snapshot(card)
    channel_ids = active_channels(before)
    args.output.mkdir(parents=True, exist_ok=True)
    saved_frame_bytes = FRAME_BYTES + WIDTH * len(channel_ids)
    needed = (target if args.seconds else args.rate * 10) * saved_frame_bytes
    if shutil.disk_usage(args.output).free < needed + 100 * 1024**2:
        raise RuntimeError('원본 + 채널별 WAV를 저장할 공간이 부족합니다.')
    folder = create_session_folder(args.output, args.label)
    raw_path, _ = recording_files(folder, args.rate)
    command = ['arecord', '-D', card['device'], '-t', 'raw', '-f', 'S32_LE', '-c', '16',
               '-r', str(args.rate), '-s', str(target), '--disable-resample', '--disable-channels',
               '--disable-format', '--disable-softvol', '--fatal-errors', '-v']
    meta = {'status': 'recording', 'created_at': now(), 'sample_rate': args.rate,
            'channels': CHANNELS, 'sample_format': 'S32_LE', 'wav_bits': 32, 'software_gain_db': 0,
            'requested_seconds': args.seconds, 'device': card, 'mixer_before': before,
            'active_channels': channel_ids,
            'muted_channels': [ch for ch in range(1, CHANNELS + 1) if ch not in channel_ids],
            'channel_selection_source': 'Mic Capture Switch, index=0; snapshot before capture',
            'mixer_checks': 'before countdown, immediately before capture, after capture; not continuous',
            'arecord_command': command, 'error': None}
    write_json(folder / 'metadata.json', meta)
    progress(phase='starting', folder=str(folder), sample_rate=args.rate, device=card,
             frames=0, duration_seconds=0, software_gain_db=0, active_channels=channel_ids,
             muted_channels=meta['muted_channels'])
    print(f"저장 위치: {folder}\n{card['device']} | {args.rate} Hz | 16ch | gain 0 dB", flush=True)
    print(f'모노 저장 채널: {channel_ids} | raw: 16채널 원본', flush=True)
    for remaining in range(args.countdown, 0, -1):
        if should_stop():
            meta.update(status='cancelled', ended_at=now())
            write_json(folder / 'metadata.json', meta)
            raise CaptureCancelled('입력 시작 전에 녹음을 취소했습니다.')
        print(f'{remaining}초 후 시작...', flush=True)
        time.sleep(1)
    if should_stop():
        meta.update(status='cancelled', ended_at=now())
        write_json(folder / 'metadata.json', meta)
        raise CaptureCancelled('입력 시작 전에 녹음을 취소했습니다.')
    frames, last_update = 0, 0
    digest = hashlib.sha256()
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    proc = None
    try:
        meta['mixer_at_capture_start'] = mixer_snapshot(card)
        require_same_mixer(before, meta['mixer_at_capture_start'])
        with ExitStack() as stack:
            writer = new_wav(stack, raw_path, CHANNELS, args.rate)
            log = stack.enter_context((folder / 'capture.log').open('w'))
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=ENV, start_new_session=True)
            stack.callback(proc.stdout.close)
            selector = stack.enter_context(selectors.DefaultSelector())
            selector.register(proc.stdout, selectors.EVENT_READ)
            pending = b''
            last_data = time.monotonic()
            stop_sent = None
            meta['started_at'] = now()
            print('녹음 시작! Ctrl+C로 종료합니다.', flush=True)
            while True:
                interrupted = interrupted or should_stop()
                if interrupted and stop_sent is None:
                    proc.send_signal(signal.SIGINT)
                    stop_sent = time.monotonic()
                if time.monotonic() - last_data > 5:
                    raise RuntimeError('5초 동안 입력 데이터가 없습니다. USB 연결을 확인하세요.')
                if stop_sent is not None and time.monotonic() - stop_sent > 3:
                    raise RuntimeError('녹음 프로세스가 종료 요청에 응답하지 않습니다.')
                if not selector.select(timeout=0.1):
                    continue
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    break
                last_data = time.monotonic()
                if frames == 0:
                    hw = Path(f"/proc/asound/card{card['index']}/pcm0c/sub0/hw_params").read_text()
                    meta['active_hw_params'] = hw
                    # A very short take may have closed already; the verbose ALSA
                    # setup in capture.log is also checked after process exit.
                    if hw.strip() != 'closed' and not all(t in hw for t in ('format: S32_LE', 'channels: 16', f'rate: {args.rate} (')):
                        raise RuntimeError(f'실제 입력 형식이 요청과 다릅니다:\n{hw}')
                pending += data
                length = len(pending) // FRAME_BYTES * FRAME_BYTES
                block, pending = pending[:length], pending[length:]
                writer.writeframesraw(block)
                digest.update(block)
                frames += length // FRAME_BYTES
                if frames == length // FRAME_BYTES and frames:
                    progress(phase='recording', frames=frames, duration_seconds=frames / args.rate)
                if frames - last_update >= args.rate:
                    print(f'  {frames / args.rate:.1f}초 수신', flush=True)
                    last_update = frames
                    progress(phase='recording', frames=frames, duration_seconds=frames / args.rate,
                             input_level=block_levels(block))
                    if shutil.disk_usage(folder).free < frames * WIDTH * len(channel_ids) + 100 * 1024**2:
                        raise RuntimeError('채널별 WAV용 공간이 부족해 녹음을 중단했습니다.')
            result = proc.wait(timeout=3)
            meta['arecord_returncode'] = result
            if pending:
                raise RuntimeError('입력 끝에 불완전한 PCM 프레임이 있습니다.')
            log.flush()
            log_text = (folder / 'capture.log').read_text()
            if re.search(r'overrun|xrun|read error|input/output error', log_text, re.I):
                raise RuntimeError('ALSA 입력 오류가 발견됐습니다. capture.log를 확인하세요.')
            if result != 0 and not interrupted:
                raise RuntimeError(f'arecord 종료 코드 {result}: {log_text[-1500:]}')
            if frames and not re.search(rf'^\s*rate\s*:\s*{args.rate}\s*$', log_text, re.M):
                raise RuntimeError('ALSA에서 요청한 샘플레이트로 녹음했는지 확인하지 못했습니다.')
            if not interrupted and frames != target:
                raise RuntimeError(f'프레임 수 불일치: {frames}/{target}')
            meta['status'] = ('cancelled' if frames == 0 else 'stopped') if interrupted else ('complete' if args.seconds else 'wav_size_limit')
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
            meta.update(status='error', error=f"{meta.get('error') or ''}\n종료 시 입력 설정 검증 실패: {exc}".strip())
        write_json(folder / 'metadata.json', meta)
    if frames:
        progress(phase='finalizing', frames=frames, duration_seconds=frames / args.rate)
        print('녹음 종료. 채널 분리 및 전체 샘플 검증 중...', flush=True)
        try:
            finalize(folder, raw_path, meta, digest.hexdigest())
        except Exception as exc:
            meta.update(status='error', error=f'파일 분리/검증 실패: {exc}')
            write_json(folder / 'metadata.json', meta)
            raise
    if meta['status'] == 'error':
        raise RuntimeError(f"{meta['error']}\n진단 파일: {folder}")
    if meta['status'] == 'wav_size_limit':
        print('단일 RIFF WAV 크기 한도에 도달해 종료했습니다.', flush=True)
    if frames:
        print(f'완료: 원본 1개 + 모노 {len(channel_ids)}개\n재생: arrplay "{folder}"', flush=True)
    else:
        print('입력 시작 전에 녹음을 취소했습니다.', flush=True)
    return 0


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


def recording_arguments(parser, *, background=False):
    parser.add_argument('--seconds', type=float, default=0 if background else 10,
                        help='0은 종료 명령까지 (단일 WAV 한도 적용)')
    parser.add_argument('--rate', type=int, default=16000, choices=RATES)
    parser.add_argument('--card', '--device', dest='card', help='arrdevices의 ALSA 카드 ID 또는 번호')
    parser.add_argument('--output', type=Path, default=RECORDINGS)
    parser.add_argument('--label', default='')
    parser.add_argument('--countdown', type=int, default=0 if background else 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    devices = sub.add_parser('devices', help='UMA16 연결과 현재 입력 게인 확인')
    devices.add_argument('--card')
    devices.add_argument('--verbose', action='store_true', help='USB 스트림·믹서 상세 정보')
    record = sub.add_parser('record', help='증폭 없이 16채널 녹음')
    recording_arguments(record)
    start = sub.add_parser('start', help='백그라운드 녹음 시작; arrstop으로 종료')
    recording_arguments(start, background=True)
    start.add_argument('device_index', nargs='?', help='arrdevices의 ALSA 카드 번호 또는 ID')
    sub.add_parser('stop', help='녹음 종료 후 raw + 켜진 채널 WAV 저장·검증까지 대기')
    status_parser = sub.add_parser('status', help='백그라운드 녹음 상태·경로·입력 레벨 확인')
    status_parser.add_argument('--json', action='store_true', help='자동화용 JSON 상태 출력')
    worker = sub.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('--token', required=True)
    worker.add_argument('--lock-fd', required=True, type=int)
    player = sub.add_parser('play', help='선택 채널을 원래 크기로 재생 (gain 0 dB)')
    player.add_argument('path', type=Path, help='세션 폴더 또는 PCM WAV 파일')
    player.add_argument('--channel', type=int, help='물리 채널 번호; 기본: 세션의 첫 활성 채널, 파일은 CH1')
    player.add_argument('--start', type=float, default=0, help='재생 시작 위치(초)')
    player.add_argument('--seconds', type=float, help='재생 길이(초)')
    player.add_argument('--check', action='store_true', help='소리를 내지 않고 구간·레벨만 검사')
    player.add_argument('--gain-db', type=float, choices=(0.0,), default=0.0,
                        help='이 무증폭 버전에서는 0만 허용 (기본 0)')
    verify = sub.add_parser('verify', help='저장된 세션의 raw + 선택 채널 전체 샘플 재검증')
    verify.add_argument('path', type=Path)
    args = parser.parse_args()
    try:
        if args.command in ('start', 'stop', 'status', '_worker', 'record'):
            import uma16_control
            if args.command == 'start':
                if args.device_index is not None:
                    if args.card is not None:
                        raise ValueError('카드 위치 인자와 --card/--device 중 하나만 지정하세요.')
                    args.card = args.device_index
                return uma16_control.start(args)
            if args.command == 'stop':
                return uma16_control.stop()
            if args.command == 'status':
                state = uma16_control.status()
                if args.json:
                    print(json.dumps(state, ensure_ascii=False, indent=2))
                else:
                    uma16_control.print_status(state)
                return 0
            if args.command == '_worker':
                return uma16_control.worker(args.token, args.lock_fd)
            return uma16_control.foreground(args)
        if args.command == 'play':
            return play(args)
        if args.command == 'devices':
            cards = [find_card(args.card)] if args.card is not None else list_cards()
            if not cards:
                raise RuntimeError('UMA16을 찾을 수 없습니다. USB 연결을 확인하세요.')
            for card in cards:
                print(f"{card['index']} | {card['id']} | ALSA | {card['device']}")
                print(f"  선택: arrstart {card['index']} 또는 arrstart {card['id']}")
                snapshot = mixer_snapshot(card)
                enabled = active_channels(snapshot)
                print(f'  켜진 채널: {enabled} (마스터 및 해당 입력 0 dB)')
                print(f'  저장: raw 16채널 1개 + 모노 {len(enabled)}개')
                if args.verbose:
                    print(card['stream'])
                    print(json.dumps(snapshot, ensure_ascii=False, indent=2))
        if args.command == 'verify':
            meta = json.loads((args.path / 'metadata.json').read_text())
            result = verify_files(args.path / meta['files']['raw'],
                                  [args.path / p for p in meta['files']['channels']],
                                  meta['verification']['raw_pcm_sha256'],
                                  meta['files'].get('channel_ids', meta.get('active_channels')))
            print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, wave.Error, subprocess.SubprocessError) as exc:
        print(f'오류: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\n취소했습니다.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    sys.exit(main())
