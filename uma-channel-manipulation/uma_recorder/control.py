"""Local background lifecycle for the Ubuntu UMA16 recorder.

An inherited flock covers startup, capture and finalization. Stop requests name
a random session token; no PID from a stale file is ever sent a signal.
"""
from argparse import Namespace
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from . import audio, capture
from .common import ROOT, RECORDINGS, MAX_FRAMES, now, write_json

ACTIVE_PHASES = {'starting', 'recording', 'finalizing'}


class Controller:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.runtime = self.root / '.uma'
        self.state_path = self.runtime / 'state.json'
        self.last_path = self.runtime / 'last.json'
        self.lock_path = self.runtime / 'recorder.lock'

    def setup(self):
        self.runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
        (self.runtime / 'results').mkdir(mode=0o700, exist_ok=True)

    @staticmethod
    def read(path):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None

    def lock(self):
        self.setup()
        handle = self.lock_path.open('a+b')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise RuntimeError('이미 녹음 또는 파일 저장 중입니다. umastatus / umastop을 사용하세요.')
        return handle

    @contextmanager
    def transaction(self):
        """Serialize initial state publication with status/stop observations."""
        self.setup()
        with (self.runtime / 'commands.lock').open('a+b') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def status(self):
        with self.transaction(), self.lock_path.open('a+b') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                state = self.read(self.state_path) or {'phase': 'starting', 'sample_rate': 16000}
                return dict(state, active=True, recording=state.get('phase') == 'recording')
            # Holding the unlocked lifetime lock makes this idle snapshot stable.
            state = self.read(self.state_path)
            if state and state.get('phase') in ACTIVE_PHASES:
                return dict(state, active=False, recording=False, phase='error',
                            error='녹음 프로세스가 비정상 종료됐습니다. 해당 세션의 로그를 확인하세요.')
            result = {'active': False, 'recording': False, 'phase': 'idle',
                      'default_output': str(RECORDINGS)}
            last = self.read(self.last_path) or state
            if last:
                result['last_session'] = last
            return result

    def initialize(self, args):
        token = secrets.token_hex(16)
        options = {k: getattr(args, k) for k in ('seconds', 'rate', 'card', 'output', 'label', 'countdown', 'channel_config')}
        options['output'] = str(Path(options['output']).resolve())
        state = {'token': token, 'phase': 'starting', 'ready': False, 'created_at': now(),
                 'sample_rate': args.rate, 'channels': 16, 'software_gain_db': 0,
                 'frames': 0, 'duration_seconds': 0, 'folder': None, 'options': options,
                 'max_duration_seconds': MAX_FRAMES / args.rate,
                 'channel_config': args.channel_config,
                 'error': None}
        write_json(self.state_path, state)
        return state

    def stop_path(self, token):
        if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
            raise ValueError('Invalid recorder session token')
        return self.runtime / ('stop_' + token)

    def result_path(self, token):
        self.stop_path(token)  # Validate before using as a path component.
        return self.runtime / 'results' / (token + '.json')

    def execute(self, state):
        token = state['token']
        stop_path = self.stop_path(token)
        args = Namespace(**state['options'])
        args.output = Path(args.output)
        state['pid'] = os.getpid()  # Diagnostic only; never used to stop a process.

        def progress(**fields):
            state.update(fields, updated_at=now())
            if fields.get('phase') == 'recording':
                state['ready'] = True
            write_json(self.state_path, state)

        code = 0
        try:
            progress(phase='starting')
            if stop_path.exists():
                raise capture.CaptureCancelled('시작 요청을 취소했습니다.')
            capture.capture(args, progress=progress, should_stop=stop_path.exists)
            metadata = self.read(Path(state['folder']) / 'metadata.json') if state['folder'] else None
            state['phase'] = metadata['status'] if metadata else 'cancelled'
            if metadata:
                state.update(frames=metadata.get('frames', 0),
                             duration_seconds=metadata.get('duration_seconds', 0),
                             verification=metadata.get('verification'),
                             active_channels=metadata.get('active_channels', list(range(1, 17))),
                             muted_channels=metadata.get('muted_channels', []))
        except capture.CaptureCancelled as exc:
            state.update(phase='cancelled', message=str(exc))
        except BaseException as exc:
            code = 1
            state.update(phase='error', error=str(exc) or type(exc).__name__)
            print('녹음 오류: ' + state['error'], file=sys.stderr, flush=True)
        finally:
            state.update(ended_at=now(), exit_code=code)
            write_json(self.result_path(token), state)
            write_json(self.last_path, state)
            write_json(self.state_path, state)
            stop_path.unlink(missing_ok=True)
        return code

    def foreground(self, args):
        with self.transaction():
            handle = self.lock()
            try:
                state = self.initialize(args)
            except BaseException:
                handle.close()
                raise
        with handle:
            return self.execute(state)

    def worker(self, token, lock_fd):
        # The launching process passes its locked descriptor to close the gap
        # between reserving a recording and the worker taking ownership.
        expected = self.lock_path.stat()
        actual = os.fstat(lock_fd)
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            raise RuntimeError('잘못된 녹음 잠금 파일입니다.')
        with os.fdopen(lock_fd, 'a+b'):
            state = self.read(self.state_path)
            if not state or state['token'] != token:
                raise RuntimeError('녹음 시작 상태가 일치하지 않습니다.')
            return self.execute(state)

    def start(self, args):
        with self.transaction(), self.lock() as handle:
            state = self.initialize(args)
            token = state['token']
            command = [sys.executable, str(ROOT / 'uma.py'), '_worker',
                       '--token', token, '--lock-fd', str(handle.fileno())]
            try:
                with (self.runtime / 'recorder_process.log').open('a', encoding='utf-8') as log:
                    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                            stderr=subprocess.STDOUT, cwd=self.root, close_fds=True,
                                            pass_fds=(handle.fileno(),), start_new_session=True)
            except OSError as exc:
                state.update(phase='error', error=str(exc), ended_at=now(), exit_code=1)
                write_json(self.state_path, state)
                write_json(self.last_path, state)
                raise
            # Closing this parent's descriptor MUST NOT explicitly LOCK_UN:
            # the child holds the same open file description until finalization.
        deadline = time.monotonic() + 20 + max(0, min(args.countdown, 60))
        try:
            while time.monotonic() < deadline:
                current = self.read(self.state_path)
                if not current or current.get('token') != token:
                    current = self.read(self.result_path(token))
                if current and current.get('phase') == 'error':
                    raise RuntimeError(current['error'])
                if current and current.get('ready'):
                    print(f"녹음 시작 확인: {current['folder']}", flush=True)
                    enabled = current.get('active_channels', list(range(1, 17)))
                    print(f"{args.rate} Hz | raw 16채널 | 모노 저장 {enabled} | 입력 게인 0 dB", flush=True)
                    print(f'umastatus: 상태 확인 / umastop: 종료 후 {len(enabled) + 1}개 WAV 저장·검증', flush=True)
                    if args.seconds == 0:
                        print(f'단일 WAV 크기 한도: 약 {MAX_FRAMES / args.rate / 60:.1f}분', flush=True)
                    return 0
                if proc.poll() is not None:
                    raise RuntimeError((current or {}).get('error') or '녹음 시작 전에 프로세스가 종료됐습니다.')
                time.sleep(0.05)
            raise RuntimeError('녹음 시작 시간이 초과됐습니다.')
        except BaseException:
            # File-based cancellation cannot signal an unrelated, recycled PID.
            self.stop_path(token).touch(exist_ok=True)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                print('종료 요청을 보냈지만 저장이 아직 진행 중일 수 있습니다. umastatus를 확인하세요.', file=sys.stderr)
            if proc.poll() is not None:
                self.stop_path(token).unlink(missing_ok=True)
            print(f'시작 로그: {self.runtime / "recorder_process.log"}', file=sys.stderr)
            raise

    def stop(self):
        state = self.status()
        if not state['active']:
            last = state.get('last_session', state)
            if last.get('error'):
                raise RuntimeError(f"{last['error']}\n세션: {last.get('folder')}")
            print('진행 중인 녹음이 없습니다.')
            if last.get('folder'):
                print('마지막 세션: ' + last['folder'])
            return 0
        token = state.get('token')
        if not token:
            raise RuntimeError('시작 상태를 준비 중입니다. 잠시 후 umastop을 다시 실행하세요.')
        self.stop_path(token).touch(exist_ok=True)
        print('종료 요청을 보냈습니다. WAV 저장·채널 분리·전체 샘플 검증을 기다립니다.', flush=True)
        last_update = time.monotonic()
        try:
            while True:
                result = self.read(self.result_path(token))
                current = self.status()
                same_worker = current.get('active') and current.get('token') == token
                if result and not same_worker:
                    if result.get('error'):
                        raise RuntimeError(f"{result['error']}\n세션: {result.get('folder')}")
                    if result['phase'] == 'cancelled':
                        print('입력 시작 전에 취소했습니다.')
                    else:
                        print(f"저장 완료: {result['folder']}\n"
                              f"{result['duration_seconds']:.3f}초 | 원본 1개 + 모노 "
                              f"{len(result.get('active_channels', list(range(1, 17))))}개 | 모든 샘플 일치", flush=True)
                    return 0
                if not result and not same_worker:
                    raise RuntimeError(f"완료 보고서 없이 녹음 프로세스가 종료됐습니다. 확인: {state.get('folder')}")
                if time.monotonic() - last_update >= 5:
                    print('저장·검증 중: ' + str(current.get('folder')), flush=True)
                    last_update = time.monotonic()
                time.sleep(0.1)
        finally:
            # A repeated stop can race with the worker removing its request.
            if self.read(self.result_path(token)):
                self.stop_path(token).unlink(missing_ok=True)


def start(args):
    return Controller().start(args)


def stop():
    return Controller().stop()


def status():
    return Controller().status()


def worker(token, lock_fd):
    return Controller().worker(token, lock_fd)


def foreground(args):
    return Controller().foreground(args)


def print_status(state):
    labels = {'starting': '시작 준비 중', 'recording': '녹음 중', 'finalizing': '파일 저장·검증 중',
              'idle': '대기 중', 'error': '오류', 'complete': '완료', 'stopped': '종료 완료',
              'cancelled': '취소', 'wav_size_limit': '단일 WAV 한도 도달'}
    print('상태: ' + labels.get(state['phase'], state['phase']))
    details = state if state.get('active') or state.get('error') else state.get('last_session')
    if not details:
        print('기본 저장 경로: ' + state['default_output'])
        return
    if not state.get('active') and 'last_session' in state:
        print('마지막 녹음: ' + labels.get(details['phase'], details['phase']))
    print(f"길이: {details.get('duration_seconds', 0):.3f}초 | "
          f"{details['sample_rate']} Hz | 16채널 | 게인 0 dB")
    enabled = details.get('active_channels', list(range(1, 17)))
    print(f'모노 저장 채널: {enabled} | raw 1개 + 모노 {len(enabled)}개')
    if details.get('channel_config'):
        print('녹음 시작 시 설정 파일: ' + details['channel_config']['path'])
    if details.get('muted_channels'):
        print(f"시작 시 꺼진 채널: {details['muted_channels']}")
    if details.get('folder'):
        print('저장 경로: ' + details['folder'])
    if details.get('error'):
        print('오류: ' + details['error'])
    if state.get('active') and details.get('input_level'):
        print('최근 입력 블록 레벨 (dBFS):')
        print(' CH      RMS     Peak   시작 시 입력')
        for row in details['input_level']['channels']:
            print(f" {row['channel']:02d}  {audio.show_db(row['rms_dbfs']):>7}  "
                  f"{audio.show_db(row['peak_dbfs']):>7}   {'ON' if row['channel'] in enabled else 'OFF'}")
