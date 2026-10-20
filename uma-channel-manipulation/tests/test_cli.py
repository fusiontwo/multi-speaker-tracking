"""Validate public command failures without accessing a recording device."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from uma_recorder import capture, cli, common


class CommandValidationTests(unittest.TestCase):
    def test_invalid_recording_options_never_spawn_or_touch_hardware(self):
        options = [('--seconds', value) for value in ('nan', 'inf', '-1', '1e308', '0.000001')]
        options.extend([('--countdown', '-1'), ('--countdown', '61')])
        for command in ('start', 'record'):
            for option in options:
                with (
                    self.subTest(command=command, option=option),
                    patch('uma_recorder.cli.control.start') as start,
                    patch('uma_recorder.cli.control.foreground') as foreground,
                    patch('uma_recorder.alsa.run_text') as mixer,
                    redirect_stderr(io.StringIO()) as errors,
                ):
                    self.assertEqual(cli.main([command, *option]), 1)
                    self.assertIn('Error:', errors.getvalue())
                    start.assert_not_called()
                    foreground.assert_not_called()
                    mixer.assert_not_called()

    def test_recording_frame_boundaries(self):
        for rate in common.RATES:
            args = Namespace(rate=rate, seconds=0, countdown=0)
            self.assertEqual(capture.target_frames(args), common.MAX_FRAMES)
            args.seconds = 1 / rate
            self.assertEqual(capture.target_frames(args), 1)
            args.seconds = (common.MAX_FRAMES - 1) / rate
            self.assertLessEqual(capture.target_frames(args), common.MAX_FRAMES)

    def test_invalid_rate_is_rejected_before_device_discovery(self):
        args = Namespace(rate=0, seconds=1, countdown=0)
        with patch('uma_recorder.capture.find_card') as discovery:
            with self.assertRaisesRegex(ValueError, '--rate'):
                capture.capture(args)
            discovery.assert_not_called()

    def test_malformed_session_metadata_reports_an_error_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for meta in ({}, [], None, {'files': None}, {'files': [], 'verification': {}}):
                (folder / 'metadata.json').write_text(json.dumps(meta))
                with self.subTest(meta=meta), redirect_stderr(io.StringIO()) as errors:
                    self.assertEqual(cli.main(['verify', str(folder)]), 1)
                    self.assertIn('Incomplete session metadata', errors.getvalue())
                    self.assertNotIn('Traceback', errors.getvalue())

    def test_public_help_uses_english(self):
        for command in ([], ['start'], ['record'], ['devices'], ['play'], ['preview']):
            with redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as result:
                cli.main([*command, '--help'])
            self.assertEqual(result.exception.code, 0)
            self.assertTrue(output.getvalue().isascii())

    def test_malformed_playback_metadata_reports_a_clear_error(self):
        invalid = [
            None,
            [],
            {'files': None},
            {'files': {'raw': 1}},
            {'files': {'multichannel_parts': None}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for meta in invalid:
                (folder / 'metadata.json').write_text(json.dumps(meta))
                with self.subTest(meta=meta), redirect_stderr(io.StringIO()) as errors:
                    self.assertEqual(cli.main(['play', str(folder), '--check']), 1)
                    self.assertIn('metadata', errors.getvalue())
                    self.assertNotIn('Traceback', errors.getvalue())
