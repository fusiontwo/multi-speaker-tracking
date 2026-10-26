"""Create a stereo listening mix while preserving every original recording."""

import array
import hashlib
import os
import sys
import tempfile
import wave
from pathlib import Path

from .common import CHANNELS, FRAME_BYTES, WIDTH, channel_ids_or_all


def stereo_mix(data, channel_ids):  # Average selected PCM32 channels => stereo PCM32 data
    """Average selected PCM32 channels, rounding down, and copy to left/right."""
    if len(data) % FRAME_BYTES:
        raise ValueError('Incomplete PCM frame in playback preview source.')
    samples = array.array('i')
    if samples.itemsize != WIDTH:
        raise RuntimeError('32-bit C int required')
    samples.frombytes(data)
    if sys.byteorder != 'little':
        samples.byteswap()
    selected = [samples[ch - 1 :: CHANNELS] for ch in channel_ids]
    stereo = array.array('i')
    for frame in zip(*selected):
        # Python integers cannot overflow; an average stays within PCM32 bounds.
        value = sum(frame) // len(channel_ids)
        stereo.extend((value, value))
    if sys.byteorder != 'little':
        stereo.byteswap()
    return stereo.tobytes()


def check_source(reader):
    if (reader.getnchannels(), reader.getsampwidth(), reader.getcomptype()) != (
        CHANNELS,
        WIDTH,
        'NONE',
    ):
        raise ValueError('Playback preview requires a 16-channel PCM32 raw WAV.')


def verify_preview(source, target, channel_ids):
    """Check every mixed sample, duration, format, and source/output PCM hash."""
    channel_ids = channel_ids_or_all(channel_ids)
    source_hash, preview_hash = hashlib.sha256(), hashlib.sha256()
    frames = 0
    with wave.open(str(source), 'rb') as raw, wave.open(str(target), 'rb') as preview:
        check_source(raw)
        rate = raw.getframerate()
        if (
            preview.getnchannels(),
            preview.getsampwidth(),
            preview.getframerate(),
            preview.getnframes(),
            preview.getcomptype(),
        ) != (2, WIDTH, rate, raw.getnframes(), 'NONE'):
            raise ValueError('Playback preview WAV format or length mismatch.')
        while data := raw.readframes(8192):
            expected = stereo_mix(data, channel_ids)
            count = len(data) // FRAME_BYTES
            actual = preview.readframes(count)
            if actual != expected:
                raise ValueError('Playback preview samples differ from the selected-channel mean.')
            source_hash.update(data)
            preview_hash.update(actual)
            frames += count
        if frames != raw.getnframes() or frames == 0:
            raise ValueError('Empty or truncated playback preview source.')
    return {
        'channel_ids': channel_ids,
        'mixing': 'mean_selected_channels',
        'rounding': 'floor_to_int32',
        'output_channels': 2,
        'sample_rate': rate,
        'sample_format': 'S32_LE',
        'frames': frames,
        'source_pcm_sha256': source_hash.hexdigest(),
        'pcm_sha256': preview_hash.hexdigest(),
        'all_samples_match': True,
    }


def write_preview(source, target, channel_ids):  # generate a stereo listening WAV
    """Publish a complete, verified preview; never overwrite an existing file."""
    source, target = Path(source), Path(target)
    channel_ids = channel_ids_or_all(channel_ids)
    if source.resolve() == target.resolve():
        raise ValueError('Playback preview must be separate from the raw recording.')
    if target.exists():
        return verify_preview(source, target, channel_ids)
    with wave.open(str(source), 'rb') as raw:
        check_source(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.preview-', dir=target.parent) as directory:
            temporary = Path(directory) / 'preview.wav'
            with wave.open(str(temporary), 'wb') as writer:
                writer.setparams((2, WIDTH, raw.getframerate(), 0, 'NONE', 'not compressed'))
                while data := raw.readframes(8192):
                    writer.writeframesraw(stereo_mix(data, channel_ids))
            result = verify_preview(source, temporary, channel_ids)
            # A hard link publishes atomically and refuses concurrent replacement.
            os.link(temporary, target)
    return result
