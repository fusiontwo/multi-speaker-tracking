"""Exercise playback routing and samples without opening a speaker or microphone."""

import io
import json
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from uma_recorder import cli, common, playback


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / 'session'
        self.raw = self.folder / 'raw' / 'session_raw_16ch_16000Hz_PCM32.wav'
        self.raw.parent.mkdir(parents=True)
        self.ids = [3, 5, 12, 14]
        self.frames = []
        for index in range(8):
            frame = [0] * 16
            for channel, value in zip(self.ids, (100003, -200001, 400007, 800009)):
                frame[channel - 1] = value * (index + 1)
            self.frames.append(frame)
        with wave.open(str(self.raw), 'wb') as writer:
            writer.setparams((16, 4, 16000, 0, 'NONE', 'not compressed'))
            writer.writeframes(b''.join(struct.pack('<16i', *frame) for frame in self.frames))
        common.write_json(
            self.folder / 'metadata.json',
            {
                'active_channels': self.ids,
                'files': {'raw': str(self.raw.relative_to(self.folder))},
            },
        )
        self.originals = {
            path: path.read_bytes() for path in (self.raw, self.folder / 'metadata.json')
        }

    def test_session_and_direct_raw_mix_all_recorded_channels(self):
        expected = b''.join(
            struct.pack('<ii', value, value)
            for frame in self.frames
            for value in [sum(frame[ch - 1] for ch in self.ids) // len(self.ids)]
        )
        previews = []

        def spawn(command, **kwargs):
            self.assertEqual(command[:3], ['pw-play', '--volume', '1.0'])
            target = Path(command[-1])
            previews.append(target)
            with wave.open(str(target), 'rb') as reader:
                self.assertEqual(reader.getparams()[:4], (2, 4, 16000, len(self.frames)))
                self.assertEqual(reader.readframes(len(self.frames)), expected)
            return Mock(wait=Mock(return_value=0))

        for source in (self.folder, self.raw):
            with (
                self.subTest(source=source),
                patch('uma_recorder.playback.shutil.which', return_value='/usr/bin/pw-play'),
                patch('uma_recorder.playback.subprocess.Popen', side_effect=spawn) as player,
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(cli.main(['play', str(source)]), 0)
                player.assert_called_once()
                self.assertIn('Channels [3, 5, 12, 14] -> stereo mean', output.getvalue())
        self.assertTrue(all(not path.exists() for path in previews))
        self.assertEqual(self.originals, {path: path.read_bytes() for path in self.originals})

    def test_check_reports_mix_levels_and_exact_requested_interval(self):
        with (
            patch('uma_recorder.playback.subprocess.Popen') as player,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(
                cli.main(
                    [
                        'play',
                        str(self.raw),
                        '--start',
                        str(2 / 16000),
                        '--seconds',
                        str(3 / 16000),
                        '--check',
                    ]
                ),
                0,
            )
        info = json.loads(output.getvalue())
        self.assertEqual(info['channel_ids'], self.ids)
        self.assertEqual(info['mixing'], 'mean_selected_channels')
        self.assertEqual(info['frames'], 3)
        self.assertEqual(info['start_seconds'], 2 / 16000)
        self.assertIsNotNone(info['rms_dbfs'])
        player.assert_not_called()
        target = self.folder / 'interval.wav'
        playback.prepare_playback(self.raw, target, None, 2 / 16000, 3 / 16000, channel_ids=self.ids)
        expected = b''.join(
            struct.pack('<ii', value, value)
            for frame in self.frames[2:5]
            for value in [sum(frame[ch - 1] for ch in self.ids) // len(self.ids)]
        )
        with wave.open(str(target), 'rb') as reader:
            self.assertEqual(reader.readframes(10), expected)

    def test_mix_supports_16_and_24_bit_pcm_at_original_rate(self):
        for width in (2, 3):
            source = self.raw.parent / f'pcm{width * 8}.wav'
            frames = []
            for values in ((-100, 30, 20, 11), (100, 0, 0, 0)):
                frame = [0] * 16
                for channel, value in zip(self.ids, values):
                    frame[channel - 1] = value
                frames.append(frame)
            with wave.open(str(source), 'wb') as writer:
                writer.setparams((16, width, 48000, 0, 'NONE', 'not compressed'))
                writer.writeframes(
                    b''.join(
                        value.to_bytes(width, 'little', signed=True)
                        for frame in frames
                        for value in frame
                    )
                )
            target = self.folder / f'mix{width * 8}.wav'
            playback.prepare_playback(source, target, None, channel_ids=self.ids)
            with wave.open(str(target), 'rb') as reader:
                self.assertEqual(reader.getparams()[:4], (2, width, 48000, 2))
                self.assertEqual(
                    reader.readframes(2),
                    b''.join(
                        value.to_bytes(width, 'little', signed=True) * 2 for value in (-10, 25)
                    ),
                )

    def test_explicit_channel_override_preserves_samples_including_muted_channels(self):
        for channel in (1, 3, 14):
            with self.subTest(channel=channel), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    cli.main(['play', str(self.raw), '--channel', str(channel), '--check']), 0
                )
                info = json.loads(output.getvalue())
                self.assertEqual(info['channel'], channel)
                self.assertNotIn('mixing', info)
                self.assertEqual(playback.playback_channels(self.raw, channel), [channel])
                target = self.folder / f'channel_{channel}.wav'
                playback.prepare_playback(self.raw, target, channel)
                expected = b''.join(
                    struct.pack('<ii', frame[channel - 1], frame[channel - 1])
                    for frame in self.frames
                )
                with wave.open(str(target), 'rb') as reader:
                    self.assertEqual(reader.readframes(len(self.frames)), expected)

    def test_unassociated_raw_uses_all_channels_without_inheriting_nearby_selection(self):
        other = self.raw.parent / 'other.wav'
        other.write_bytes(self.originals[self.raw])
        self.assertEqual(playback.playback_channels(other), list(range(1, 17)))
        (self.folder / 'metadata.json').unlink()
        self.assertEqual(playback.playback_channels(self.raw), list(range(1, 17)))

    def test_individual_mono_file_uses_its_only_channel(self):
        mono = self.folder / 'multi-array' / 'channel_14.wav'
        mono.parent.mkdir()
        with wave.open(str(mono), 'wb') as writer:
            writer.setparams((1, 4, 16000, 0, 'NONE', 'not compressed'))
            writer.writeframes(b''.join(struct.pack('<i', row[13]) for row in self.frames))
        self.assertEqual(playback.playback_channels(mono), [1])
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['play', str(mono), '--check']), 0)
        self.assertIsNotNone(json.loads(output.getvalue())['rms_dbfs'])
