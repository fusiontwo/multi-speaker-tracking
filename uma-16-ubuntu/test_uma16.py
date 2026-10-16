"""Signal preservation tests; no microphone or third-party packages required."""
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

import uma16


class SignalIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Include full scale, tiny signals, negative samples and nonzero low bits.
        self.values = [-2**31, -2**31 + 1, -8388609, -256, -1, 0, 1, 127,
                       255, 256, 65537, 8388607, 123456789, 2**30, 2**31 - 2, 2**31 - 1]
        self.frames = [self.values[i:] + self.values[:i] for i in range(16)] * 7
        self.data = b''.join(struct.pack('<16i', *frame) for frame in self.frames)
        self.raw = self.root / 'raw.wav'
        self.write_wav(self.raw, self.data, 16)

    def write_wav(self, path, data, channels, width=4, rate=16000):
        with wave.open(str(path), 'wb') as out:
            out.setparams((channels, width, rate, 0, 'NONE', 'not compressed'))
            out.writeframes(data)

    def test_every_sample_and_low_bit_survives_split(self):
        files, levels = uma16.split_and_measure(self.raw, self.root / 'mono')
        for ch, file in enumerate(files):
            with wave.open(str(file), 'rb') as reader:
                expected = b''.join(struct.pack('<i', frame[ch]) for frame in self.frames)
                self.assertEqual(reader.readframes(len(self.frames)), expected)
                self.assertEqual(reader.getnframes(), len(self.frames))
        result = uma16.verify_files(self.raw, files, hashlib.sha256(self.data).hexdigest())
        self.assertTrue(result['capture_payload_sha256_matches'])
        self.assertTrue(result['all_16_channels_bit_exact'])
        self.assertEqual(levels[0]['peak_dbfs'], 0)

    def test_corrupt_mono_detected(self):
        files, _ = uma16.split_and_measure(self.raw, self.root / 'mono')
        with files[5].open('r+b') as f:
            f.seek(48)
            original = f.read(1)
            f.seek(48)
            f.write(bytes([original[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'CH06'):
            uma16.verify_files(self.raw, files)

    def test_capture_payload_hash_mismatch_detected(self):
        files, _ = uma16.split_and_measure(self.raw, self.root / 'mono')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            uma16.verify_files(self.raw, files, '0' * 64)

    def test_no_overwrite_existing_channels(self):
        folder = self.root / 'mono'
        folder.mkdir()
        marker = folder / 'channel_01.wav'
        marker.write_bytes(b'existing recording')
        with self.assertRaises(FileExistsError):
            uma16.split_and_measure(self.raw, folder)
        self.assertEqual(marker.read_bytes(), b'existing recording')

    def test_truncated_raw_rejected(self):
        self.raw.write_bytes(self.raw.read_bytes()[:-64])
        with self.assertRaisesRegex(ValueError, 'Truncated raw'):
            uma16.split_and_measure(self.raw, self.root / 'mono')

    def test_partial_frame_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete PCM'):
            uma16.mono_bytes(b'\0' * 63, 0)

    def test_player_preserves_selected_samples_in_both_speakers(self):
        preview = self.root / 'stereo.wav'
        uma16.prepare_playback(self.raw, preview, 7)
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
        uma16.prepare_playback(source, preview, 1)
        with wave.open(str(preview), 'rb') as reader:
            self.assertEqual(reader.getsampwidth(), 3)
            self.assertEqual(reader.readframes(5), b''.join(data[i:i+3] * 2 for i in range(0, len(data), 3)))

    def test_invalid_playback_channel(self):
        for channel in [0, 17]:
            with self.assertRaises(ValueError):
                uma16.prepare_playback(self.raw, self.root / 'preview.wav', channel)

    def test_playback_range_is_sample_exact(self):
        preview = self.root / 'range.wav'
        info = uma16.prepare_playback(self.raw, preview, 2, start=16 / 16000, seconds=32 / 16000)
        expected = b''.join(struct.pack('<ii', row[1], row[1]) for row in self.frames[16:48])
        with wave.open(str(preview), 'rb') as reader:
            self.assertEqual(reader.readframes(1000), expected)
        self.assertEqual(info['frames'], 32)
        self.assertEqual(info['software_gain_db'], 0)

    def test_check_only_preserves_source(self):
        before = self.raw.read_bytes()
        info = uma16.prepare_playback(self.raw, None, 1)
        self.assertEqual(info['frames'], len(self.frames))
        self.assertEqual(before, self.raw.read_bytes())

    def test_bad_playback_ranges_rejected(self):
        for start, seconds in [(-1, None), (float('nan'), None), (0, 0), (0, float('inf')), (99, None)]:
            with self.assertRaises(ValueError):
                uma16.prepare_playback(self.raw, None, 1, start, seconds)

    def test_windows_style_names_collision_and_metadata_playback(self):
        with patch('uma16.datetime') as clock:
            clock.now.return_value.strftime.return_value = '20261017_010000'
            first = uma16.create_session_folder(self.root, 'meeting')
            second = uma16.create_session_folder(self.root, 'meeting')
        self.assertEqual(first.name, '20261017_010000_meeting')
        self.assertEqual(second.name, '20261017_010000_meeting_02')
        raw, channels = uma16.recording_files(first, 48000)
        self.assertEqual(raw.name, '20261017_010000_meeting_raw_16ch_48000Hz_PCM32.wav')
        self.assertEqual(channels[15].name, '20261017_010000_meeting_channel_16_48000Hz_PCM32.wav')
        self.write_wav(raw, self.data, 16, rate=48000)
        actual, _ = uma16.split_and_measure(raw, first / 'multi-array')
        self.assertEqual(actual, channels)
        uma16.write_json(first / 'metadata.json', {'files': {'raw': str(raw.relative_to(first))}})
        self.assertEqual(uma16.playback_source(first), raw)
        self.assertTrue(uma16.verify_files(raw, channels)['all_16_channels_bit_exact'])

    def test_legacy_session_playback_remains_supported(self):
        folder = self.root / 'legacy'
        (folder / 'raw').mkdir(parents=True)
        raw = folder / 'raw' / 'uma16_raw_16ch.wav'
        self.write_wav(raw, self.data, 16)
        self.assertEqual(uma16.playback_source(folder), raw)

    def test_live_meter_does_not_modify_signal(self):
        before = bytes(self.data)
        info = uma16.block_levels(self.data)
        self.assertEqual(self.data, before)
        self.assertEqual(info['frames'], len(self.frames))
        self.assertEqual(info['channels'][0]['peak_dbfs'], 0)

    def test_rms_scale_and_zero_signal(self):
        meter = uma16.Levels(16000)
        for ch in range(16):
            value = 2**30 if ch == 0 else 0
            meter.add(ch, struct.pack('<i', value) * 400)
            meter.add(ch, struct.pack('<i', -value) * 1200)
        report = meter.report()
        self.assertAlmostEqual(report[0]['rms_dbfs'], 20 * math.log10(0.5))
        self.assertAlmostEqual(report[0]['loudest_100ms_rms_dbfs'], 20 * math.log10(0.5))
        self.assertIsNone(report[1]['rms_dbfs'])
        self.assertIsNone(report[1]['peak_dbfs'])

    def test_nonzero_or_muted_input_rejected(self):
        for text in ['[100%] [-1.00dB] [on]\n' * 16, '[100%] [0.00dB] [off]\n' * 16]:
            with patch('uma16.run_text', return_value=text):
                with self.assertRaisesRegex(RuntimeError, '0 dB'):
                    uma16.mixer_snapshot({'id': 'UMA16v2'})

    def test_all_seventeen_input_controls_must_be_unity(self):
        texts = ['[100%] [0.00dB] [on]\n' * 16, '[100%] [0.00dB] [on]\n']
        with patch('uma16.run_text', side_effect=texts) as command:
            result = uma16.mixer_snapshot({'id': 'UMA16v2'})
            self.assertEqual(len(result['Mic,0']['db']), 16)
            self.assertEqual(result['Mic,1']['db'], [0.0])
            self.assertEqual(command.call_count, 2)


if __name__ == '__main__':
    unittest.main()
