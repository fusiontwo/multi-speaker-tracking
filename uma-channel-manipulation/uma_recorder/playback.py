"""Play one physical channel as stereo without changing its PCM samples."""

import json
import math
import shutil
import subprocess
import tempfile
import wave
from contextlib import ExitStack
from pathlib import Path

from .audio import dbfs, mono_bytes, new_wav, read_session_metadata
from .common import channel_ids_or_all


def prepare_playback(source, target, channel, start=0, seconds=None):
    """Duplicate one unmodified PCM channel to stereo for normal speakers."""
    with wave.open(str(source), 'rb') as reader, ExitStack() as stack:
        if not math.isfinite(start) or start < 0:
            raise ValueError('--start must be finite and nonnegative')
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError('--seconds must be finite and positive')
        width, channels = reader.getsampwidth(), reader.getnchannels()
        if width not in (2, 3, 4) or type(channel) is not int or not 1 <= channel <= channels:
            raise ValueError('Expected a 16/24/32-bit PCM WAV and a valid channel number.')
        if start >= reader.getnframes() / reader.getframerate():
            raise ValueError('The selected interval contains no audio.')
        first = int(start * reader.getframerate())
        count = reader.getnframes() - first
        if seconds is not None and seconds < count / reader.getframerate():
            count = min(count, int(seconds * reader.getframerate()))
        if count <= 0:
            raise ValueError('The selected interval contains no audio.')
        reader.setpos(first)
        writer = (
            new_wav(stack, target, 2, reader.getframerate(), width) if target is not None else None
        )
        frames = 0
        squares, peak = 0, 0
        while frames < count:
            data = reader.readframes(min(8192, count - frames))
            if not data:
                raise ValueError('Empty or truncated WAV')
            mono = mono_bytes(data, channel - 1, channels, width)
            for i in range(0, len(mono), width):
                value = int.from_bytes(mono[i : i + width], 'little', signed=True)
                squares += value * value
                peak = max(peak, abs(value))
            if writer is not None:
                stereo = bytearray(len(mono) * 2)
                for b in range(width):
                    stereo[b :: width * 2] = mono[b::width]
                    stereo[b + width :: width * 2] = mono[b::width]
                writer.writeframesraw(stereo)
            frames += len(mono) // width
        if frames != count:
            raise ValueError('Empty or truncated WAV')
        return {
            'file': str(source),
            'channel': channel,
            'sample_rate': reader.getframerate(),
            'frames': frames,
            'duration_seconds': frames / reader.getframerate(),
            'start_seconds': first / reader.getframerate(),
            'software_gain_db': 0,
            'rms_dbfs': dbfs(math.sqrt(squares / frames) / 2 ** (width * 8 - 1)),
            'peak_dbfs': dbfs(peak / 2 ** (width * 8 - 1)),
        }


def playback_source(path):
    source = path.expanduser().resolve()
    if source.is_dir():
        metadata = source / 'metadata.json'
        if metadata.exists():
            files = read_session_metadata(source).get('files', {})
            if not isinstance(files, dict):
                raise ValueError('Session metadata files must be a JSON object.')
            parts = files.get('multichannel_parts', [])
            if not isinstance(parts, list):
                raise ValueError('Session metadata multichannel_parts must be a list.')
            if len(parts) > 1:
                raise ValueError(
                    'This session has multiple raw WAV files. Specify a WAV file directly.'
                )
            raw = files.get('raw') or files.get('multichannel')
            if raw is not None and not isinstance(raw, str):
                raise ValueError('Session metadata raw WAV path must be a string.')
            if raw:
                return source / raw
        legacy = source / 'raw' / 'uma16_raw_16ch.wav'
        candidates = list((source / 'raw').glob('*_raw_16ch_*Hz_PCM*.wav'))
        if legacy.exists():
            return legacy
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            'Cannot select a unique raw WAV in this session. Specify a WAV file directly.'
        )
    return source


def playback_channel(path, requested=None):
    if requested is not None:
        return requested
    path = path.expanduser()
    if path.is_dir() and (path / 'metadata.json').exists():
        meta = read_session_metadata(path)
        return channel_ids_or_all(meta.get('active_channels'))[0]
    return 1


def play(args):
    source = playback_source(args.path)
    channel = playback_channel(args.path, args.channel)
    if args.check:
        print(
            json.dumps(
                prepare_playback(source, None, channel, args.start, args.seconds),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    with tempfile.TemporaryDirectory(prefix='uma16_play_') as tmp:
        preview = Path(tmp) / 'unity_stereo.wav'
        prepare_playback(source, preview, channel, args.start, args.seconds)
        print(f'CH{channel:02d} -> identical left/right samples | playback gain 0 dB', flush=True)
        print('System speaker/headphone volume is unchanged.', flush=True)
        if shutil.which('pw-play'):
            command = ['pw-play', '--volume', '1.0', str(preview)]
        else:
            command = ['aplay', '-D', 'default', str(preview)]
        proc = subprocess.Popen(command, start_new_session=True)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return 130
