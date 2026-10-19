"""Configuration boundaries and session snapshots; no hardware required."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tests.helpers import source_for
from uma_recorder import cli
from uma_recorder.config import ChannelConfig, load_config


class ConfigurationTests(unittest.TestCase):
    def test_exact_physical_ids_including_first_and_last(self):
        for ids in ([3, 5, 12, 14], [1], [16], list(range(1, 17))):
            selection = ChannelConfig.from_source(source_for(ids))
            self.assertEqual(list(selection.active_channels), ids)
            self.assertEqual(ChannelConfig.from_snapshot(selection.snapshot()), selection)

    def test_invalid_flags_ids_missing_duplicates_and_all_off(self):
        source = source_for([3, 5, 12, 14])
        invalid = [
            source.replace('3: True', "3: 'True'"),
            source.replace('3: True', '3: 1'),
            source.replace('1: False, ', ''),
            source.replace('1: False', '0: False'),
            source.replace('16: False', '17: False'),
            source.replace('1: False', 'True: False'),
            source.replace('1: False', '1.0: False'),
            source.replace('1: False', '1: False, 1: True'),
            source_for([]),
            source + source,
            'CHANNEL_ENABLED = {',
            '',
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                ChannelConfig.from_source(text)

    def test_settings_are_literals_not_executed_code(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'executed'
            source = f"open({str(marker)!r}, 'w').write('bad')\n" + source_for([3])
            with self.assertRaises(ValueError):
                ChannelConfig.from_source(source)
            self.assertFalse(marker.exists())

    def test_saved_selection_survives_later_edits_or_deleted_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.py'
            path.write_text(source_for([3, 5, 12, 14]))
            snapshot = load_config(path).snapshot()
            path.write_text(source_for([1, 16]))
            self.assertEqual(load_config(path).active_channels, (1, 16))
            path.unlink()
            self.assertEqual(ChannelConfig.from_snapshot(snapshot).active_channels, (3, 5, 12, 14))

    def test_corrupted_snapshot_rejected(self):
        snapshot = ChannelConfig.from_source(source_for([3])).snapshot()
        snapshot['source'] = source_for([4])
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            ChannelConfig.from_snapshot(snapshot)

    def test_malformed_snapshot_is_a_validation_error(self):
        for snapshot in (None, [], {}, {'source': 1, 'path': 'config.py'}):
            with self.subTest(snapshot=snapshot), self.assertRaises(ValueError):
                ChannelConfig.from_snapshot(snapshot)

    def test_snapshot_flags_must_remain_booleans(self):
        snapshot = ChannelConfig.from_source(source_for([3])).snapshot()
        snapshot['channel_enabled']['3'] = 1
        with self.assertRaises(ValueError):
            ChannelConfig.from_snapshot(snapshot)

    def test_invalid_config_never_starts_worker_or_accesses_mixer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.py'
            path.write_text(source_for([]))
            with (
                patch('uma_recorder.cli.control.start') as start,
                patch('uma_recorder.alsa.run_text') as mixer,
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(cli.main(['start', '--config', str(path)]), 1)
            start.assert_not_called()
            mixer.assert_not_called()

    def test_start_snapshots_specified_config_before_spawning(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'channels.py'
            path.write_text(source_for([1, 16]))
            with (
                patch('uma_recorder.cli.control.start', return_value=0) as start,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main(['start', '--config', str(path), 'UMA16v2']), 0)
            args = start.call_args.args[0]
            self.assertEqual(args.card, 'UMA16v2')
            self.assertEqual(
                ChannelConfig.from_snapshot(args.channel_config).active_channels, (1, 16)
            )

    def test_stop_does_not_depend_on_current_config_validity(self):
        with (
            patch('uma_recorder.cli.load_config', side_effect=AssertionError('must not load')),
            patch('uma_recorder.cli.control.stop', return_value=0) as stop,
        ):
            self.assertEqual(cli.main(['stop']), 0)
            stop.assert_called_once_with()
