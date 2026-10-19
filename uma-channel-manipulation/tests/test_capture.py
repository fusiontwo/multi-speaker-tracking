"""Capture cancellation checks without an audio device."""

import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tests.helpers import source_for
from uma_recorder import capture
from uma_recorder.config import ChannelConfig


class CancellationTests(unittest.TestCase):
    def test_countdown_interrupt_saves_cancelled_metadata_without_opening_device(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            args = Namespace(
                rate=16000,
                seconds=1,
                countdown=3,
                card=None,
                output=Path(directory),
                label='cancelled',
                channel_config=ChannelConfig.from_source(source_for([3, 5, 12, 14])).snapshot(),
            )
            stack.enter_context(
                patch('uma_recorder.capture.find_card', return_value={'device': 'test'})
            )
            stack.enter_context(patch('uma_recorder.capture.check_stream'))
            stack.enter_context(
                patch('uma_recorder.capture.device_lock', return_value=nullcontext())
            )
            stack.enter_context(patch('uma_recorder.capture.require_idle_device'))
            stack.enter_context(
                patch(
                    'uma_recorder.capture.apply_channels', return_value={'before': {}, 'after': {}}
                )
            )
            stack.enter_context(
                patch('uma_recorder.capture.time.sleep', side_effect=KeyboardInterrupt)
            )
            process = stack.enter_context(patch('uma_recorder.capture.subprocess.Popen'))
            stack.enter_context(redirect_stdout(StringIO()))
            with self.assertRaises(capture.CaptureCancelled):
                capture.capture(args)
            process.assert_not_called()
            (folder,) = args.output.iterdir()
            meta = json.loads((folder / 'metadata.json').read_text())
            self.assertEqual(meta['status'], 'cancelled')
            self.assertEqual(meta['active_channels'], [3, 5, 12, 14])
            self.assertIn('ended_at', meta)
            self.assertEqual(list(folder.rglob('*.wav')), [])
