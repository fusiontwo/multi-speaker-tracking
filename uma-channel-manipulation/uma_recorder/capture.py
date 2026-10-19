"""Raw ALSA capture and finalization using a frozen channel configuration."""
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import time

from .common import CHANNELS, WIDTH, FRAME_BYTES, MAX_FRAMES, ENV, now, write_json
from .audio import create_session_folder, recording_files, new_wav, block_levels, finalize
from .alsa import find_card, check_stream, mixer_snapshot, require_same_mixer
from .alsa import apply_channels, device_lock, require_idle_device
from .config import ChannelConfig


class CaptureCancelled(Exception):
    pass


def _capture(args, card, selection, progress=None, should_stop=lambda: False):
    progress = progress or (lambda **kwargs: None)
    if not math.isfinite(args.seconds) or args.seconds < 0:
        raise ValueError('--seconds must be finite and nonnegative (0 = until Ctrl+C)')
    target = int(args.rate * args.seconds) if args.seconds else MAX_FRAMES
    if not 1 <= target <= MAX_FRAMES:
        raise ValueError(f'단일 WAV 한도: 최대 {MAX_FRAMES / args.rate:.1f}초. 더 짧게 녹음하세요.')
    if not 0 <= args.countdown <= 60:
        raise ValueError('--countdown must be between 0 and 60')
    channel_ids = list(selection.active_channels)
    args.output.mkdir(parents=True, exist_ok=True)
    saved_frame_bytes = FRAME_BYTES + WIDTH * len(channel_ids)
    needed = (target if args.seconds else args.rate * 10) * saved_frame_bytes
    if shutil.disk_usage(args.output).free < needed + 100 * 1024**2:
        raise RuntimeError('원본 + 채널별 WAV를 저장할 공간이 부족합니다.')
    if should_stop():
        raise CaptureCancelled('입력 설정 전에 녹음을 취소했습니다.')
    mixer_setup = apply_channels(card, channel_ids)
    before = mixer_setup['after']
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
            'channel_selection_source': 'CHANNEL_ENABLED snapshot; applied and verified before capture',
            'channel_config': selection.snapshot(), 'mixer_before_apply': mixer_setup['before'],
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
        print(f'완료: 원본 1개 + 모노 {len(channel_ids)}개\n재생: umaplay "{folder}"', flush=True)
    else:
        print('입력 시작 전에 녹음을 취소했습니다.', flush=True)
    return 0


def capture(args, progress=None, should_stop=lambda: False):
    selection = ChannelConfig.from_snapshot(args.channel_config)
    card = find_card(args.card)
    check_stream(card, args.rate)
    with device_lock(card):
        require_idle_device(card)
        return _capture(args, card, selection, progress, should_stop)
