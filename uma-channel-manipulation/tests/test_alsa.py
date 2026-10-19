"""Mixer setup and failure isolation with a stateful ALSA control model."""

import copy
import tempfile
import unittest
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from tests.helpers import source_for
from uma_recorder import alsa, capture
from uma_recorder.config import ChannelConfig


class MixerModel:
    def __init__(self):
        self.controls = {
            'name=Mic Capture Volume,index=0': list(range(112, 128)),
            'name=Mic Capture Volume,index=1': [120],
            'name=Mic Capture Switch,index=0': ['on'] * 16,
            'name=Mic Capture Switch,index=1': ['off'],
        }
        self.writes = []
        self.fail_once = False
        self.ignore_channel_write = False

    def run(self, command):
        operation, control = command[3:5]
        if operation == 'sget':
            index = control[-1]
            volumes = self.controls[f'name=Mic Capture Volume,index={index}']
            switches = self.controls[f'name=Mic Capture Switch,index={index}']
            return ''.join(
                f'[{volume - 127:.2f}dB] [{flag}]\n' for volume, flag in zip(volumes, switches)
            )
        if operation == 'cget':
            return '  : values=' + ','.join(map(str, self.controls[control])) + '\n'
        self.writes.append(command)
        if operation == 'sset':
            assert command[5] == '0dB'
            key = f'name=Mic Capture Volume,index={control[-1]}'
            self.controls[key] = [127] * len(self.controls[key])
        elif operation == 'cset':
            if self.fail_once and control == 'name=Mic Capture Switch,index=1':
                self.fail_once = False
                raise RuntimeError('USB setup failure')
            if self.ignore_channel_write and control == 'name=Mic Capture Switch,index=0':
                return ''
            values = command[5].split(',')
            self.controls[control] = list(map(int, values)) if 'Volume' in control else values
        else:
            raise AssertionError(command)
        return ''


class MixerSetupTests(unittest.TestCase):
    card = {'id': 'TEST_UMA16', 'index': 99999}

    def test_selected_physical_channels_and_unity_gain_are_applied(self):
        for ids in ([3, 5, 12, 14], [1, 16], list(range(1, 17))):
            model = MixerModel()
            with patch('uma_recorder.alsa.run_text', side_effect=model.run):
                result = alsa.apply_channels(self.card, ids)
            self.assertEqual(alsa.active_channels(result['after']), ids)
            flags = model.controls['name=Mic Capture Switch,index=0']
            self.assertEqual(flags, ['on' if ch in ids else 'off' for ch in range(1, 17)])
            self.assertEqual(result['after']['Mic,0']['db'], [0] * 16)
            self.assertEqual(result['after']['Mic,1']['db'], [0])
            self.assertFalse(result['before']['Mic,1']['enabled'][0])

    def test_partial_setup_failure_restores_original_gains_and_switches(self):
        model = MixerModel()
        before = copy.deepcopy(model.controls)
        model.fail_once = True
        with patch('uma_recorder.alsa.run_text', side_effect=model.run):
            with self.assertRaisesRegex(RuntimeError, 'Previous input settings restored'):
                alsa.apply_channels(self.card, [3, 5, 12, 14])
        self.assertEqual(model.controls, before)

    def test_device_ignoring_selection_is_not_reported_as_success(self):
        model = MixerModel()
        model.ignore_channel_write = True
        with patch('uma_recorder.alsa.run_text', side_effect=model.run):
            with self.assertRaisesRegex(RuntimeError, 'Device settings do not match'):
                alsa.apply_channels(self.card, [3])

    def test_ignored_rollback_is_reported_as_restore_failure(self):
        model = MixerModel()
        model.fail_once = True

        def run(command):
            if command[3] == 'cset' and 'Volume' in command[4]:
                return ''  # Device ignores attempts to restore the old gains.
            return model.run(command)

        with patch('uma_recorder.alsa.run_text', side_effect=run):
            with self.assertRaisesRegex(RuntimeError, 'Restoration failed'):
                alsa.apply_channels(self.card, [3])

    def test_invalid_channel_list_causes_no_hardware_access(self):
        with patch('uma_recorder.alsa.run_text') as run:
            for ids in ([], [0], [17], [1, 1]):
                with self.assertRaises(ValueError):
                    alsa.apply_channels(self.card, ids)
        run.assert_not_called()

    def test_device_lock_excludes_another_project_copy(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Path, 'home', return_value=Path(directory)),
        ):
            with alsa.device_lock(self.card):
                with self.assertRaisesRegex(RuntimeError, 'in use'):
                    with alsa.device_lock(self.card):
                        self.fail('lock admitted another recorder')
            with alsa.device_lock(self.card):
                pass

    def test_busy_external_capture_never_changes_mixer(self):
        args = Namespace(
            card=None,
            rate=16000,
            seconds=1,
            countdown=0,
            channel_config=ChannelConfig.from_source(source_for([3])).snapshot(),
        )
        with (
            patch('uma_recorder.capture.find_card', return_value=self.card),
            patch('uma_recorder.capture.check_stream'),
            patch('uma_recorder.capture.device_lock', return_value=nullcontext()),
            patch(
                'uma_recorder.capture.require_idle_device',
                side_effect=RuntimeError('another recording application'),
            ),
            patch('uma_recorder.capture.apply_channels') as apply,
        ):
            with self.assertRaisesRegex(RuntimeError, 'another recording application'):
                capture.capture(args)
            apply.assert_not_called()

    def test_idle_probe_rejects_running_and_unreadable_pcm(self):
        with tempfile.TemporaryDirectory() as directory:
            status = Path(directory) / 'status'
            with patch.object(Path, 'glob', return_value=[status]):
                status.write_text('closed\n')
                alsa.require_idle_device(self.card)
                status.write_text('state: RUNNING\n')
                with self.assertRaisesRegex(RuntimeError, 'in use'):
                    alsa.require_idle_device(self.card)
            with patch.object(Path, 'glob', return_value=[]):
                with self.assertRaisesRegex(RuntimeError, 'Cannot determine'):
                    alsa.require_idle_device(self.card)
