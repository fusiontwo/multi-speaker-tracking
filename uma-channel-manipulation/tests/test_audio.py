"""Signal preservation tests; no microphone or third-party packages required."""

import base64
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from uma_recorder import alsa, audio, capture, cli, common, playback
from uma_recorder.config import ChannelConfig


class SignalIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Include full scale, tiny signals, negative samples and nonzero low bits.
        self.values = [
            -(2**31),
            -(2**31) + 1,
            -8388609,
            -256,
            -1,
            0,
            1,
            127,
            255,
            256,
            65537,
            8388607,
            123456789,
            2**30,
            2**31 - 2,
            2**31 - 1,
        ]
        self.frames = [self.values[i:] + self.values[:i] for i in range(16)] * 7
        self.data = b''.join(struct.pack('<16i', *frame) for frame in self.frames)
        self.raw = self.root / 'raw.wav'
        self.write_wav(self.raw, self.data, 16)

    def write_wav(self, path, data, channels, width=4, rate=16000):
        with wave.open(str(path), 'wb') as out:
            out.setparams((channels, width, rate, 0, 'NONE', 'not compressed'))
            out.writeframes(data)

    def test_every_sample_and_low_bit_survives_split(self):
        files, levels = audio.split_and_measure(self.raw, self.root / 'mono')
        for ch, file in enumerate(files):
            with wave.open(str(file), 'rb') as reader:
                expected = b''.join(struct.pack('<i', frame[ch]) for frame in self.frames)
                self.assertEqual(reader.readframes(len(self.frames)), expected)
                self.assertEqual(reader.getnframes(), len(self.frames))
        result = audio.verify_files(self.raw, files, hashlib.sha256(self.data).hexdigest())
        self.assertTrue(result['capture_payload_sha256_matches'])
        self.assertTrue(result['all_16_channels_bit_exact'])
        self.assertEqual(levels[0]['peak_dbfs'], 0)

    def test_corrupt_mono_detected(self):
        files, _ = audio.split_and_measure(self.raw, self.root / 'mono')
        with files[5].open('r+b') as f:
            f.seek(48)
            original = f.read(1)
            f.seek(48)
            f.write(bytes([original[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'CH06'):
            audio.verify_files(self.raw, files)

    def test_capture_payload_hash_mismatch_detected(self):
        files, _ = audio.split_and_measure(self.raw, self.root / 'mono')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            audio.verify_files(self.raw, files, '0' * 64)

    def test_no_overwrite_existing_channels(self):
        folder = self.root / 'mono'
        folder.mkdir()
        marker = folder / 'channel_01.wav'
        marker.write_bytes(b'existing recording')
        with self.assertRaises(FileExistsError):
            audio.split_and_measure(self.raw, folder)
        self.assertEqual(marker.read_bytes(), b'existing recording')

    def test_truncated_raw_rejected(self):
        self.raw.write_bytes(self.raw.read_bytes()[:-64])
        with self.assertRaisesRegex(ValueError, 'Truncated raw'):
            audio.split_and_measure(self.raw, self.root / 'mono')

    def test_partial_frame_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete PCM'):
            audio.mono_bytes(b'\0' * 63, 0)

    def test_invalid_pcm_dimensions_and_indices_rejected(self):
        for index, channels, width in [
            (-1, 16, 4),
            (16, 16, 4),
            (True, 16, 4),
            (0, 0, 4),
            (0, 16, 0),
            (0, 16, -1),
        ]:
            with (
                self.subTest(index=index, channels=channels, width=width),
                self.assertRaises(ValueError),
            ):
                audio.mono_bytes(self.data, index, channels, width)

    def test_player_preserves_selected_samples_in_both_speakers(self):
        preview = self.root / 'stereo.wav'
        playback.prepare_playback(self.raw, preview, 7)
        expected = b''.join(struct.pack('<ii', frame[6], frame[6]) for frame in self.frames)
        with wave.open(str(preview), 'rb') as reader:
            self.assertEqual(reader.getnchannels(), 2)
            self.assertEqual(reader.getsampwidth(), 4)
            self.assertEqual(reader.readframes(len(self.frames)), expected)
        self.assertEqual(self.raw.read_bytes()[44:], self.data)

    def test_pcm24_playback_preserves_quiet_low_bits(self):
        source = self.root / 'mono24.wav'
        data = b''.join(v.to_bytes(3, 'little', signed=True) for v in [-8388608, -1, 0, 1, 8388607])
        self.write_wav(source, data, 1, width=3)
        preview = self.root / 'stereo24.wav'
        playback.prepare_playback(source, preview, 1)
        with wave.open(str(preview), 'rb') as reader:
            self.assertEqual(reader.getsampwidth(), 3)
            self.assertEqual(
                reader.readframes(5), b''.join(data[i : i + 3] * 2 for i in range(0, len(data), 3))
            )

    def test_invalid_playback_channel(self):
        for channel in [0, 17, True, 1.5]:
            with self.assertRaises(ValueError):
                playback.prepare_playback(self.raw, self.root / 'preview.wav', channel)

    def test_playback_range_is_sample_exact(self):
        preview = self.root / 'range.wav'
        info = playback.prepare_playback(self.raw, preview, 2, start=16 / 16000, seconds=32 / 16000)
        expected = b''.join(struct.pack('<ii', row[1], row[1]) for row in self.frames[16:48])
        with wave.open(str(preview), 'rb') as reader:
            self.assertEqual(reader.readframes(1000), expected)
        self.assertEqual(info['frames'], 32)
        self.assertEqual(info['software_gain_db'], 0)

    def test_check_only_preserves_source(self):
        before = self.raw.read_bytes()
        info = playback.prepare_playback(self.raw, None, 1)
        self.assertEqual(info['frames'], len(self.frames))
        self.assertEqual(before, self.raw.read_bytes())

    def test_bad_playback_ranges_rejected(self):
        for start, seconds in [
            (-1, None),
            (float('nan'), None),
            (0, 0),
            (0, float('inf')),
            (99, None),
        ]:
            with self.assertRaises(ValueError):
                playback.prepare_playback(self.raw, None, 1, start, seconds)

    def test_extreme_playback_ranges_do_not_overflow(self):
        with self.assertRaisesRegex(ValueError, 'contains no audio'):
            playback.prepare_playback(self.raw, None, 1, start=1e308)
        info = playback.prepare_playback(self.raw, None, 1, seconds=1e308)
        self.assertEqual(info['frames'], len(self.frames))

    def test_session_verification_rejects_inconsistent_metadata(self):
        folder = audio.create_session_folder(self.root, 'metadata')
        raw, _ = audio.recording_files(folder, 16000)
        self.write_wav(raw, self.data, 16)
        meta = {'status': 'complete', 'sample_rate': 16000, 'active_channels': [3, 5, 12, 14]}
        with redirect_stdout(io.StringIO()):
            audio.finalize(folder, raw, meta, hashlib.sha256(self.data).hexdigest())
        self.assertEqual(audio.verify_session(folder)['verified_channel_ids'], [3, 5, 12, 14])
        corruptions = [
            ('files', 'channel_ids', None),
            ('files', 'channel_ids', [4, 6, 13, 15]),
            ('files', 'channels', None),
            ('files', 'raw', '../raw.wav'),
            ('verification', 'raw_pcm_sha256', None),
            ('verification', 'raw_pcm_sha256', '0' * 64),
            (None, 'frames', 999),
            (None, 'sample_rate', 48000),
        ]
        for section, key, value in corruptions:
            modified = json.loads(json.dumps(meta))
            target = modified[section] if section else modified
            target[key] = value
            common.write_json(folder / 'metadata.json', modified)
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                audio.verify_session(folder)

    def test_windows_style_names_collision_and_metadata_playback(self):
        with patch('uma_recorder.audio.datetime') as clock:
            clock.now.return_value.strftime.return_value = '20261017_010000'
            first = audio.create_session_folder(self.root, 'meeting')
            second = audio.create_session_folder(self.root, 'meeting')
        self.assertEqual(first.name, '20261017_010000_meeting')
        self.assertEqual(second.name, '20261017_010000_meeting_02')
        raw, channels = audio.recording_files(first, 48000)
        self.assertEqual(raw.name, '20261017_010000_meeting_raw_16ch_48000Hz_PCM32.wav')
        self.assertEqual(channels[15].name, '20261017_010000_meeting_channel_16_48000Hz_PCM32.wav')
        self.write_wav(raw, self.data, 16, rate=48000)
        actual, _ = audio.split_and_measure(raw, first / 'multi-array')
        self.assertEqual(actual, channels)
        common.write_json(first / 'metadata.json', {'files': {'raw': str(raw.relative_to(first))}})
        self.assertEqual(playback.playback_source(first), raw)
        self.assertTrue(audio.verify_files(raw, channels)['all_16_channels_bit_exact'])

    def test_legacy_session_playback_remains_supported(self):
        folder = self.root / 'legacy'
        (folder / 'raw').mkdir(parents=True)
        raw = folder / 'raw' / 'uma16_raw_16ch.wav'
        self.write_wav(raw, self.data, 16)
        self.assertEqual(playback.playback_source(folder), raw)

    def test_live_meter_does_not_modify_signal(self):
        before = bytes(self.data)
        info = audio.block_levels(self.data)
        self.assertEqual(self.data, before)
        self.assertEqual(info['frames'], len(self.frames))
        self.assertEqual(info['channels'][0]['peak_dbfs'], 0)

    def test_rms_scale_and_zero_signal(self):
        meter = audio.Levels(16000)
        for ch in range(16):
            value = 2**30 if ch == 0 else 0
            meter.add(ch, struct.pack('<i', value) * 400)
            meter.add(ch, struct.pack('<i', -value) * 1200)
        report = meter.report()
        self.assertAlmostEqual(report[0]['rms_dbfs'], 20 * math.log10(0.5))
        self.assertAlmostEqual(report[0]['loudest_100ms_rms_dbfs'], 20 * math.log10(0.5))
        self.assertIsNone(report[1]['rms_dbfs'])
        self.assertIsNone(report[1]['peak_dbfs'])

    @staticmethod
    def mixer_texts(enabled=range(1, 17), master=True, gain=0, muted_gain=0):
        channels = ''.join(
            f'[100%] [{gain if ch in enabled else muted_gain:.2f}dB] '
            f'[{"on" if ch in enabled else "off"}]\n'
            for ch in range(1, 17)
        )
        return [channels, f'[100%] [0.00dB] [{"on" if master else "off"}]\n']

    def snapshot(self, **kwargs):
        with patch('uma_recorder.alsa.run_text', side_effect=self.mixer_texts(**kwargs)):
            return alsa.mixer_snapshot({'id': 'UMA16v2'})

    def test_active_inputs_require_unity_but_muted_inputs_may_be_attenuated(self):
        with self.assertRaisesRegex(RuntimeError, '0 dB'):
            alsa.active_channels(self.snapshot(enabled=[2, 8], gain=-1))
        self.assertEqual(
            alsa.active_channels(self.snapshot(enabled=[2, 8], muted_gain=-10)), [2, 8]
        )

    def test_partial_switch_selection_including_last_channel(self):
        for enabled in ([2, 8, 9, 15], [16], [3, 5, 12, 14]):
            self.assertEqual(alsa.active_channels(self.snapshot(enabled=enabled)), enabled)

    def test_master_mute_and_no_enabled_channel_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'Master'):
            alsa.active_channels(self.snapshot(master=False))
        with self.assertRaisesRegex(RuntimeError, 'No microphones'):
            alsa.active_channels(self.snapshot(enabled=[]))

    def test_unparseable_mixer_read_is_not_assumed_all_on(self):
        with patch('uma_recorder.alsa.run_text', return_value='[100%] [0.00dB] [on]\n' * 15):
            with self.assertRaisesRegex(RuntimeError, 'Cannot read 16'):
                alsa.mixer_snapshot({'id': 'UMA16v2'})

    def test_changes_to_switches_or_volumes_are_detected(self):
        before = self.snapshot(enabled=[2, 8])
        alsa.require_same_mixer(before, self.snapshot(enabled=[2, 8]))
        for after in (
            self.snapshot(),
            self.snapshot(enabled=[2, 8], master=False),
            self.snapshot(enabled=[2, 8], gain=-1),
        ):
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                alsa.require_same_mixer(before, after)

    def test_all_seventeen_input_controls_must_be_unity(self):
        texts = ['[100%] [0.00dB] [on]\n' * 16, '[100%] [0.00dB] [on]\n']
        with patch('uma_recorder.alsa.run_text', side_effect=texts) as command:
            result = alsa.mixer_snapshot({'id': 'UMA16v2'})
            self.assertEqual(len(result['Mic,0']['db']), 16)
            self.assertEqual(result['Mic,1']['db'], [0.0])
            self.assertEqual(command.call_count, 2)
            self.assertEqual(alsa.active_channels(result), list(range(1, 17)))

    def test_sparse_selection_preserves_physical_ids_samples_and_raw(self):
        before = self.raw.read_bytes()
        for i, ids in enumerate(([2, 8, 9, 15], [16], [3, 5, 12, 14], [1, 16])):
            folder = self.root / f'mono_{i}'
            files, levels = audio.split_and_measure(self.raw, folder, ids)
            self.assertEqual(len(list(folder.glob('*.wav'))), len(ids))
            for ch, path in zip(ids, files):
                self.assertIn(f'_channel_{ch:02d}_', path.name)
                with wave.open(str(path), 'rb') as reader:
                    self.assertEqual(
                        reader.readframes(len(self.frames)),
                        b''.join(struct.pack('<i', frame[ch - 1]) for frame in self.frames),
                    )
            result = audio.verify_files(self.raw, files, hashlib.sha256(self.data).hexdigest(), ids)
            self.assertTrue(result['all_saved_channels_bit_exact'])
            self.assertIsNone(result['all_16_channels_bit_exact'])
            self.assertEqual(result['verified_channel_ids'], ids)
            self.assertEqual(len(levels), 16)
        self.assertEqual(self.raw.read_bytes(), before)

    def test_wrong_sparse_channel_mapping_detected(self):
        files, _ = audio.split_and_measure(self.raw, self.root / 'mono', [2, 8, 9, 15])
        with self.assertRaisesRegex(ValueError, 'CH01'):
            audio.verify_files(self.raw, files, channel_ids=[1, 8, 9, 15])
        with self.assertRaisesRegex(ValueError, 'file count'):
            audio.verify_files(self.raw, files[:-1], channel_ids=[2, 8, 9, 15])

    def test_invalid_channel_lists_rejected(self):
        for ids in ([], [0], [17], [2, 2], [True], ['2']):
            with self.assertRaises(ValueError):
                audio.split_and_measure(self.raw, self.root / 'mono', ids)

    def test_enabled_silent_channel_is_saved_without_energy_heuristic(self):
        self.write_wav(self.raw, b'\0' * len(self.data), 16)
        files, _ = audio.split_and_measure(self.raw, self.root / 'mono', [16])
        self.assertEqual(len(files), 1)
        self.assertTrue(
            audio.verify_files(self.raw, files, channel_ids=[16])['all_saved_channels_bit_exact']
        )

    def test_partial_session_metadata_verification_and_default_playback(self):
        folder = audio.create_session_folder(self.root, 'partial')
        ids = [2, 8, 9, 15]
        raw, _ = audio.recording_files(folder, 16000)
        self.write_wav(raw, self.data, 16)
        meta = {'status': 'complete', 'sample_rate': 16000, 'active_channels': ids}
        with redirect_stdout(io.StringIO()):
            audio.finalize(folder, raw, meta, hashlib.sha256(self.data).hexdigest())
        saved = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(saved['files']['wav_count'], 6)
        self.assertEqual(saved['files']['channel_ids'], ids)
        self.assertEqual(saved['files']['raw_channel_ids'], list(range(1, 17)))
        self.assertFalse(saved['levels'][0]['enabled_at_start'])
        self.assertTrue(saved['levels'][1]['enabled_at_start'])
        self.assertEqual(playback.playback_channels(folder), ids)
        self.assertEqual(playback.playback_channels(folder, 15), [15])
        self.assertEqual(playback.playback_channels(raw), ids)
        self.assertEqual(len(list(folder.rglob('*.wav'))), 6)
        self.assertTrue(audio.verify_session(folder)['playback_preview_matches_mix'])
        with patch('sys.argv', ['audio.py', 'verify', str(folder)]), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(), 0)

    def test_capture_pipeline_with_muted_channels_and_changed_end_state(self):
        # Exercise real pipe IO, WAV finalization and hashes without a microphone.
        # A process emits known PCM and the ALSA rate diagnostic instead of arecord.
        real_popen = subprocess.Popen
        read_text = Path.read_text
        encoded = base64.b64encode(self.data).decode('ascii')
        producer = (
            "import sys,base64; print('rate : 16000',file=sys.stderr); "
            f'sys.stdout.buffer.write(base64.b64decode({encoded!r}))'
        )
        card = {
            'id': 'TEST_UMA16',
            'index': 99999,
            'device': 'test',
            'stream': 'Capture:\nFormat: S32_LE\nChannels: 16\nRates: 16000',
        }
        before = self.snapshot(enabled=[2, 8, 9, 15])

        def patched_read(path, *args, **kwargs):
            if str(path).startswith('/proc/asound/card99999/'):
                return 'closed'
            return read_text(path, *args, **kwargs)

        for changed in (False, True):
            with self.subTest(changed_at_end=changed):
                output = self.root / f'pipeline_{changed}'
                args = Namespace(
                    rate=16000,
                    seconds=len(self.frames) / 16000,
                    countdown=0,
                    card=None,
                    output=output,
                    label='test',
                    channel_config=ChannelConfig.from_source(
                        'CHANNEL_ENABLED = '
                        + repr({ch: ch in [2, 8, 9, 15] for ch in range(1, 17)})
                    ).snapshot(),
                )
                after = self.snapshot(enabled=[2]) if changed else before
                with (
                    patch(
                        'uma_recorder.capture.apply_channels',
                        return_value={'before': before, 'after': before},
                    ),
                    patch('uma_recorder.capture.device_lock', return_value=nullcontext()),
                    patch('uma_recorder.capture.require_idle_device'),
                    patch('uma_recorder.capture.find_card', return_value=card),
                    patch('uma_recorder.capture.mixer_snapshot', side_effect=[before, after]),
                    patch(
                        'uma_recorder.capture.subprocess.Popen',
                        side_effect=lambda command, **kw: real_popen(
                            [sys.executable, '-c', producer], **kw
                        ),
                    ),
                    patch.object(Path, 'read_text', patched_read),
                    redirect_stdout(io.StringIO()),
                ):
                    if changed:
                        with self.assertRaisesRegex(
                            RuntimeError, 'Input settings verification failed'
                        ):
                            capture.capture(args)
                    else:
                        self.assertEqual(capture.capture(args), 0)
                (folder,) = output.iterdir()
                meta = json.loads((folder / 'metadata.json').read_text())
                self.assertEqual(meta['status'], 'error' if changed else 'complete')
                self.assertEqual(meta['active_channels'], [2, 8, 9, 15])
                self.assertEqual(meta['mixer_after'], after)
                self.assertEqual(len(list(folder.rglob('*.wav'))), 6)
                self.assertTrue(meta['verification']['capture_payload_sha256_matches'])
                self.assertTrue(meta['verification']['all_saved_channels_bit_exact'])
                self.assertTrue(audio.verify_session(folder)['playback_preview_matches_mix'])


if __name__ == '__main__':
    unittest.main()
