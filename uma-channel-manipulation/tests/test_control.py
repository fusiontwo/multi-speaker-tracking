"""Recorder lifecycle tests without opening an audio device."""

import io
import tempfile
import threading
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from uma_recorder import capture as capture_module
from uma_recorder import common
from uma_recorder.config import load_config
from uma_recorder.control import Controller


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.control = Controller(self.root)
        self.args = Namespace(
            seconds=0,
            rate=16000,
            card=None,
            output=self.root / 'recordings',
            label='',
            countdown=0,
            channel_config=load_config().snapshot(),
        )

    def test_lifetime_lock_rejects_second_recorder(self):
        with self.control.lock():
            with self.assertRaisesRegex(RuntimeError, 'Already recording'):
                self.control.lock()
        with self.control.lock():
            pass

    def test_dead_worker_is_error_not_success(self):
        with self.control.lock():
            self.control.initialize(self.args)
        state = self.control.status()
        self.assertFalse(state['active'])
        self.assertEqual(state['phase'], 'error')
        with self.assertRaisesRegex(RuntimeError, 'exited unexpectedly'):
            self.control.stop()

    def test_starting_status_uses_frozen_channel_selection(self):
        with self.control.lock():
            state = self.control.initialize(self.args)
            current = self.control.status()
            expected = [
                int(ch)
                for ch, enabled in self.args.channel_config['channel_enabled'].items()
                if enabled
            ]
            self.assertEqual(current['active_channels'], expected)
            self.assertEqual(current['token'], state['token'])
            self.assertEqual(current['phase'], 'starting')
            self.assertTrue(current['active'])

    def test_invalid_duration_does_not_replace_saved_state(self):
        self.control.setup()
        previous = {'phase': 'complete', 'token': 'a' * 32}
        common.write_json(self.control.state_path, previous)
        self.args.seconds = float('nan')
        with self.assertRaises(ValueError):
            self.control.initialize(self.args)
        self.assertEqual(self.control.read(self.control.state_path), previous)

    def test_failed_startup_does_not_make_idle_stop_fail(self):
        error = 'UMA16 is in use by another recording application. Stop that recording first.'
        with (
            patch('uma_recorder.control.capture.capture', side_effect=RuntimeError(error)),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.control.foreground(self.args), 1)
        state = self.control.status()
        self.assertFalse(state['active'])
        self.assertEqual(state['last_session']['error'], error)
        with self.control.lock():
            pass
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.control.stop(), 0)
            self.assertEqual(self.control.stop(), 0)
        self.assertIn('No recording is active.', output.getvalue())
        self.assertIn('Last startup failed: ' + error, output.getvalue())
        self.assertIn(str(self.control.runtime / 'recorder_process.log'), output.getvalue())
        self.assertNotIn('Session: None', output.getvalue())
        self.assertEqual(self.control.status(), state)
        self.assertFalse(list(self.control.runtime.glob('stop_*')))

    def test_capture_failure_is_reported_and_lock_released(self):
        folder = self.root / 'session'
        folder.mkdir()

        def fail(args, progress, should_stop):
            progress(phase='recording', folder=str(folder), frames=16000)
            raise RuntimeError('capture failed')

        with (
            patch('uma_recorder.control.capture.capture', side_effect=fail),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.control.foreground(self.args), 1)
        self.assertFalse(self.control.status()['active'])
        with self.control.lock():
            pass
        with self.assertRaises(RuntimeError) as error:
            self.control.stop()
        self.assertIn('capture failed', str(error.exception))
        self.assertIn('Session: ' + str(folder), str(error.exception))

    def test_stop_reports_failure_of_active_startup_with_log_path(self):
        with self.control.lock():
            state = self.control.initialize(self.args)
        state.update(phase='error', error='device busy')
        common.write_json(self.control.result_path(state['token']), state)
        with patch.object(
            self.control,
            'status',
            side_effect=[dict(state, active=True), dict(state, active=False)],
        ):
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as error:
                self.control.stop()
        self.assertIn('device busy', str(error.exception))
        self.assertIn(str(self.control.runtime / 'recorder_process.log'), str(error.exception))
        self.assertNotIn('Session: None', str(error.exception))
        self.assertFalse(self.control.stop_path(state['token']).exists())

    def test_stop_before_capture_is_cancelled(self):
        with self.control.lock():
            state = self.control.initialize(self.args)
            self.control.stop_path(state['token']).touch()
            with patch('uma_recorder.control.capture.capture') as capture:
                self.assertEqual(self.control.execute(state), 0)
                capture.assert_not_called()
        self.assertEqual(self.control.status()['last_session']['phase'], 'cancelled')
        self.assertFalse(self.control.stop_path(state['token']).exists())

    def test_stale_stop_request_cannot_stop_new_session(self):
        self.control.setup()
        self.control.stop_path('a' * 32).touch()

        def capture(args, progress, should_stop):
            self.assertFalse(should_stop())
            raise capture_module.CaptureCancelled('test complete')

        with patch('uma_recorder.control.capture.capture', side_effect=capture):
            self.assertEqual(self.control.foreground(self.args), 0)

    def test_stop_waits_for_finalization_and_releases_lock(self):
        ready = threading.Event()
        stopped = threading.Event()
        finished = threading.Event()
        errors = []
        folder = self.root / 'session'
        folder.mkdir()

        def capture(args, progress, should_stop):
            try:
                progress(
                    phase='recording',
                    folder=str(folder),
                    frames=16000,
                    duration_seconds=1,
                    active_channels=[2, 8, 9, 15],
                )
                ready.set()
                for _ in range(500):
                    if should_stop():
                        break
                    stopped.wait(0.01)
                else:
                    raise RuntimeError('Test stop request timed out')
                progress(phase='finalizing')
                self.assertEqual(self.control.status()['phase'], 'finalizing')
                with self.assertRaises(RuntimeError):
                    self.control.lock()
                common.write_json(
                    folder / 'metadata.json',
                    {
                        'status': 'stopped',
                        'frames': 16000,
                        'duration_seconds': 1,
                        'active_channels': [2, 8, 9, 15],
                        'verification': {'all_saved_channels_bit_exact': True},
                    },
                )
                finished.set()
            except BaseException as exc:
                errors.append(exc)
                raise

        with (
            patch('uma_recorder.control.capture.capture', side_effect=capture),
            redirect_stdout(io.StringIO()) as output,
        ):
            worker = threading.Thread(target=lambda: self.control.foreground(self.args))
            worker.start()
            try:
                self.assertTrue(ready.wait(5))
                self.assertEqual(self.control.stop(), 0)
                self.assertTrue(finished.is_set())
                self.assertFalse(self.control.status()['active'])
                self.assertEqual(self.control.stop(), 0)
            finally:
                stopped.set()
                worker.join(timeout=6)
            self.assertFalse(worker.is_alive())
            self.assertEqual(errors, [])
            self.assertIn('4 mono WAVs', output.getvalue())
            self.assertEqual(
                self.control.status()['last_session']['active_channels'], [2, 8, 9, 15]
            )

    def test_spawn_failure_does_not_leave_active_lock(self):
        with patch('uma_recorder.control.subprocess.Popen', side_effect=OSError('spawn failed')):
            with self.assertRaises(OSError):
                self.control.start(self.args)
        self.assertFalse(self.control.status()['active'])
        self.assertEqual(self.control.status()['last_session']['phase'], 'error')


if __name__ == '__main__':
    unittest.main()
