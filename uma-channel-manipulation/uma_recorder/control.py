"""Hold an inherited lock through capture; stop workers with session tokens."""

import fcntl
import json
import os
import secrets
import subprocess
import sys
import time
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

from . import audio, capture
from .common import CHANNELS, MAX_FRAMES, RECORDINGS, ROOT, now, write_json
from .config import ChannelConfig

ACTIVE_PHASES = {'starting', 'recording', 'finalizing'}


class Controller:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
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
            raise RuntimeError('Already recording or saving files. Use umastatus / umastop.')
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
                return dict(
                    state,
                    active=False,
                    recording=False,
                    phase='error',
                    error='The recorder exited unexpectedly. Check the session logs.',
                )
            result = {
                'active': False,
                'recording': False,
                'phase': 'idle',
                'default_output': str(RECORDINGS),
            }
            last = self.read(self.last_path) or state
            if last:
                result['last_session'] = last
            return result

    def initialize(self, args):
        capture.target_frames(args)
        selection = ChannelConfig.from_snapshot(args.channel_config)
        token = secrets.token_hex(16)
        options = {
            k: getattr(args, k)
            for k in ('seconds', 'rate', 'card', 'output', 'label', 'countdown', 'channel_config')
        }
        options['output'] = str(Path(options['output']).resolve())
        state = {
            'token': token,
            'phase': 'starting',
            'ready': False,
            'created_at': now(),
            'sample_rate': args.rate,
            'channels': CHANNELS,
            'software_gain_db': 0,
            'active_channels': list(selection.active_channels),
            'muted_channels': [
                ch for ch in range(1, CHANNELS + 1) if ch not in selection.active_channels
            ],
            'frames': 0,
            'duration_seconds': 0,
            'folder': None,
            'options': options,
            'max_duration_seconds': MAX_FRAMES / args.rate,  # Maximum duration of a single WAV file in seconds
            'channel_config': args.channel_config,
            'error': None,
        }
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
                raise capture.CaptureCancelled('Startup request cancelled.')
            capture.capture(args, progress=progress, should_stop=stop_path.exists)
            metadata = (
                self.read(Path(state['folder']) / 'metadata.json') if state['folder'] else None
            )
            state['phase'] = metadata['status'] if metadata else 'cancelled'
            if metadata:
                state.update(
                    frames=metadata.get('frames', 0),
                    duration_seconds=metadata.get('duration_seconds', 0),
                    verification=metadata.get('verification'),
                    active_channels=metadata.get('active_channels', list(range(1, 17))),
                    muted_channels=metadata.get('muted_channels', []),
                )
        except capture.CaptureCancelled as exc:
            state.update(phase='cancelled', message=str(exc))
        except BaseException as exc:
            code = 1
            state.update(phase='error', error=str(exc) or type(exc).__name__)
            print('Recording error: ' + state['error'], file=sys.stderr, flush=True)
        finally:
            state.update(ended_at=now(), exit_code=code)
            write_json(self.result_path(token), state)
            write_json(self.last_path, state)
            write_json(self.state_path, state)
            stop_path.unlink(missing_ok=True)
        return code

    def foreground(self, args):  # Execute the recorder in the current process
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
        # Inherit the lock so startup cannot race with another recorder.
        expected = self.lock_path.stat()
        actual = os.fstat(lock_fd)
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            raise RuntimeError('Invalid recorder lock file.')
        with os.fdopen(lock_fd, 'a+b'):
            state = self.read(self.state_path)
            if not state or state['token'] != token:
                raise RuntimeError('Recorder startup state does not match.')
            return self.execute(state)

    def start(self, args):  # start a new recording in a background process
        with self.transaction(), self.lock() as handle:
            state = self.initialize(args)
            token = state['token']
            command = [
                sys.executable,
                str(self.root / 'uma.py'),
                '_worker',
                '--token',
                token,
                '--lock-fd',
                str(handle.fileno()),
            ]
            try:
                with (self.runtime / 'recorder_process.log').open('a', encoding='utf-8') as log:
                    proc = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=self.root,
                        close_fds=True,
                        pass_fds=(handle.fileno(),),
                        start_new_session=True,
                    )
            except OSError as exc:
                state.update(phase='error', error=str(exc), ended_at=now(), exit_code=1)
                write_json(self.state_path, state)
                write_json(self.last_path, state)
                raise
            # Close without LOCK_UN; the child still owns the shared lock.
        deadline = time.monotonic() + 20 + max(0, min(args.countdown, 60))
        try:
            while time.monotonic() < deadline:
                current = self.read(self.state_path)
                if not current or current.get('token') != token:
                    current = self.read(self.result_path(token))
                if current and current.get('phase') == 'error':
                    raise RuntimeError(current['error'])
                if current and current.get('ready'):
                    print(f'Recording started: {current["folder"]}', flush=True)
                    enabled = current.get('active_channels', list(range(1, 17)))
                    print(
                        f'{args.rate} Hz | raw 16ch | mono channels {enabled} | input gain 0 dB',
                        flush=True,
                    )
                    print(
                        f'umastatus: show status / umastop: stop and verify {len(enabled) + 1} WAV files',
                        flush=True,
                    )
                    if args.seconds == 0:
                        print(
                            f'Single WAV size limit: about {MAX_FRAMES / args.rate / 60:.1f} minutes',
                            flush=True,
                        )
                    return 0
                if proc.poll() is not None:
                    raise RuntimeError(
                        (current or {}).get('error')
                        or 'The process exited before recording started.'
                    )
                time.sleep(0.05)
            raise RuntimeError('Recording startup timed out.')
        except BaseException:
            # File-based cancellation cannot signal an unrelated, recycled PID.
            self.stop_path(token).touch(exist_ok=True)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                print(
                    'Stop requested; files may still be saving. Check umastatus.', file=sys.stderr
                )
            if proc.poll() is not None:
                self.stop_path(token).unlink(missing_ok=True)
            print(f'Startup log: {self.runtime / "recorder_process.log"}', file=sys.stderr)
            raise

    def error_details(self, state):
        if state.get('folder'):
            location = f'Session: {state["folder"]}'
        else:
            location = f'Startup log: {self.runtime / "recorder_process.log"}'
        return f'{state["error"]}\n{location}'

    def stop(self):
        state = self.status()
        if not state['active']:
            last = state.get('last_session', state)
            if last.get('error') and (
                state['phase'] != 'idle' or last.get('folder') or last.get('ready')
            ):
                raise RuntimeError(self.error_details(last))
            print('No recording is active.')
            if last.get('error'):
                print('Last startup failed: ' + self.error_details(last))
            if last.get('folder'):
                print('Last session: ' + last['folder'])
            return 0
        token = state.get('token')
        if not token:
            raise RuntimeError('Startup state is not ready. Retry umastop shortly.')
        self.stop_path(token).touch(exist_ok=True)
        print(
            'Stop requested. Waiting for WAV saving, channel splitting, and sample verification.',
            flush=True,
        )
        last_update = time.monotonic()
        try:
            while True:
                result = self.read(self.result_path(token))
                current = self.status()
                same_worker = current.get('active') and current.get('token') == token
                if result and not same_worker:
                    if result.get('error'):
                        raise RuntimeError(self.error_details(result))
                    if result['phase'] == 'cancelled':
                        print('Cancelled before capture started.')
                    else:
                        print(
                            f'Saved: {result["folder"]}\n'
                            f'{result["duration_seconds"]:.3f} seconds | 1 raw WAV + '
                            f'{len(result.get("active_channels", list(range(1, 17))))} mono WAVs | all samples match',
                            flush=True,
                        )
                    return 0
                if not result and not same_worker:
                    raise RuntimeError(
                        f'The recorder exited without a completion report. Check: {state.get("folder")}'
                    )
                if time.monotonic() - last_update >= 5:
                    print('Saving and verifying: ' + str(current.get('folder')), flush=True)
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
    labels = {
        'starting': 'Starting',
        'recording': 'Recording',
        'finalizing': 'Saving and verifying',
        'idle': 'Idle',
        'error': 'Error',
        'complete': 'Complete',
        'stopped': 'Stopped',
        'cancelled': 'Cancelled',
        'wav_size_limit': 'WAV size limit reached',
    }
    print('Status: ' + labels.get(state['phase'], state['phase']))
    details = state if state.get('active') or state.get('error') else state.get('last_session')
    if not details:
        print('Default output: ' + state['default_output'])
        return
    if not state.get('active') and 'last_session' in state:
        print('Last recording: ' + labels.get(details['phase'], details['phase']))
    print(
        f'Duration: {details.get("duration_seconds", 0):.3f} seconds | '
        f'{details["sample_rate"]} Hz | 16ch | gain 0 dB'
    )
    enabled = details.get('active_channels', list(range(1, 17)))
    print(f'Saved mono channels: {enabled} | 1 raw WAV + {len(enabled)} mono WAVs')
    if details.get('channel_config'):
        print('Config at startup: ' + details['channel_config']['path'])
    if details.get('muted_channels'):
        print(f'Muted channels at startup: {details["muted_channels"]}')
    if details.get('folder'):
        print('Output folder: ' + details['folder'])
    if details.get('error'):
        print('Error: ' + details['error'])
    if state.get('active') and details.get('input_level'):
        print('Latest input block levels (dBFS):')
        print(' CH      RMS     Peak   Input at startup')
        for row in details['input_level']['channels']:
            print(
                f' {row["channel"]:02d}  {audio.show_db(row["rms_dbfs"]):>7}  '
                f'{audio.show_db(row["peak_dbfs"]):>7}   {"ON" if row["channel"] in enabled else "OFF"}'
            )
