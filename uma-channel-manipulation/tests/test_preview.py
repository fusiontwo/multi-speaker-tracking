"""Listening mixes must stay separate from bit-exact microphone recordings."""

import hashlib
import io
import json
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

from uma_recorder import audio, cli, common, preview


class StereoPreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root / 'raw.wav'
        self.target = self.root / 'playback' / 'preview.wav'
        self.frames = [
            [2**31 - 1] * 16,
            [-(2**31)] * 16,
            list(range(-8, 8)),
            [0, 0, 1, 0, -2, 0, 0, 0, 0, 0, 0, 9, 0, -3, 0, 0],
        ]
        self.data = b''.join(struct.pack('<16i', *frame) for frame in self.frames)
        with wave.open(str(self.raw), 'wb') as writer:
            writer.setparams((16, 4, 16000, 0, 'NONE', 'not compressed'))
            writer.writeframes(self.data)
        self.original = self.raw.read_bytes()

    def test_mix_matches_exact_integer_mean_without_clipping_or_source_changes(self):
        ids = [3, 5, 12, 14]
        info = preview.write_preview(self.raw, self.target, ids)
        expected = [
            (2**31 - 1, 2**31 - 1),
            (-(2**31), -(2**31)),
            (-1, -1),  # (-6 - 4 + 3 + 5) / 4 rounds down.
            (1, 1),  # (1 - 2 + 9 - 3) / 4 rounds down.
        ]
        with wave.open(str(self.target), 'rb') as reader:
            self.assertEqual(reader.getparams()[:4], (2, 4, 16000, 4))
            self.assertEqual(list(struct.iter_unpack('<ii', reader.readframes(4))), expected)
        self.assertEqual(self.raw.read_bytes(), self.original)
        self.assertEqual(info['source_pcm_sha256'], hashlib.sha256(self.data).hexdigest())
        self.assertTrue(info['all_samples_match'])

    def test_single_channel_retains_every_bit_in_both_speakers(self):
        preview.write_preview(self.raw, self.target, [16])
        expected = b''.join(struct.pack('<ii', frame[15], frame[15]) for frame in self.frames)
        with wave.open(str(self.target), 'rb') as reader:
            self.assertEqual(reader.readframes(4), expected)

    def test_existing_correct_preview_is_reused_without_rewriting(self):
        first = preview.write_preview(self.raw, self.target, [3, 5, 12, 14])
        modified = self.target.stat().st_mtime_ns
        self.assertEqual(preview.write_preview(self.raw, self.target, [3, 5, 12, 14]), first)
        self.assertEqual(self.target.stat().st_mtime_ns, modified)

    def test_corrupt_existing_preview_is_rejected_and_not_overwritten(self):
        preview.write_preview(self.raw, self.target, [3])
        data = bytearray(self.target.read_bytes())
        data[44] ^= 1
        self.target.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'samples differ'):
            preview.write_preview(self.raw, self.target, [3])
        self.assertEqual(self.target.read_bytes(), data)
        self.assertEqual(self.raw.read_bytes(), self.original)

    def test_original_path_is_never_an_output(self):
        with self.assertRaisesRegex(ValueError, 'separate'):
            preview.write_preview(self.raw, self.raw, [3])
        self.assertEqual(self.raw.read_bytes(), self.original)

    def test_truncated_source_does_not_publish_partial_preview(self):
        self.raw.write_bytes(self.original[:-64])
        with self.assertRaisesRegex(ValueError, 'format or length mismatch|truncated'):
            preview.write_preview(self.raw, self.target, [3])
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.target.parent.iterdir()), [])

    def test_invalid_channel_selection_cannot_create_output(self):
        for ids in ([], [0], [17], [1, 1], [True]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                preview.write_preview(self.raw, self.target, ids)
        self.assertFalse(self.target.exists())

    def test_partial_pcm_frame_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete PCM'):
            preview.stereo_mix(b'\0' * 63, [3])

    def test_existing_session_export_is_verified_and_idempotent(self):
        folder = audio.create_session_folder(self.root, 'session')
        raw, _ = audio.recording_files(folder, 16000)
        raw.write_bytes(self.original)
        meta = {'status': 'complete', 'sample_rate': 16000, 'active_channels': [3, 5, 12, 14]}
        with redirect_stdout(io.StringIO()):
            audio.finalize(folder, raw, meta, hashlib.sha256(self.data).hexdigest())
        target = folder / meta['files'].pop('playback_preview')
        target.unlink()
        meta.pop('playback_preview')
        meta['files']['wav_count'] = 5
        common.write_json(folder / 'metadata.json', meta)
        originals = {p: p.read_bytes() for p in folder.rglob('*.wav')}
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['preview', str(folder)]), 0)
            timestamp = target.stat().st_mtime_ns
            self.assertEqual(cli.main(['preview', str(folder)]), 0)
        self.assertEqual(target.stat().st_mtime_ns, timestamp)
        self.assertTrue(audio.verify_session(folder)['playback_preview_matches_mix'])
        self.assertEqual(len(list(folder.rglob('*.wav'))), 6)
        self.assertEqual(originals, {p: p.read_bytes() for p in originals})
        saved = json.loads((folder / 'metadata.json').read_text())
        saved['playback_preview']['channel_ids'] = [1, 2]
        common.write_json(folder / 'metadata.json', saved)
        with self.assertRaisesRegex(ValueError, 'metadata or source hash'):
            audio.verify_session(folder)


if __name__ == '__main__':
    unittest.main()
