"""UMA16 discovery, mixer configuration and per-device capture exclusion."""

import fcntl  # os-level file manipulation
import re  # regular expression
from contextlib import contextmanager
from pathlib import Path  # Handle file & folder

from .common import CHANNELS, channel_ids_or_all, run_text


def list_cards():
    cards = []
    # ALSA (Advanced Linux Sound Architecture) Audio Path in Linux
    for path in sorted(Path('/proc/asound').glob('card[0-9]*')):
        card_id = (path / 'id').read_text().strip()
        stream_path = path / 'stream0'  # Audio stream path
        stream = stream_path.read_text() if stream_path.exists() else ''
        if 'uma16' in re.sub(r'[^a-z0-9]', '', card_id.lower()):
            cards.append({'index': int(path.name[4:]), 'id': card_id, 'stream': stream})
    for card in cards:
        card['device'] = f'hw:CARD={card["id"]},DEV=0'  # Allocate address to PCM device
    return cards


def find_card(requested=None):  # Select device
    cards = list_cards()
    selected = [
        c for c in cards if requested is None or str(requested) in (c['id'], str(c['index']))
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f'Cannot select a unique UMA16 device: {[c["id"] for c in cards]}. Check the USB connection and --card.'
        )
    return selected[0]


def check_stream(card, rate):  # Check audio format & sampling frequency
    capture = card['stream'].partition('Capture:')[2]  # List of input stream
    if not re.search(r'Format: S32_LE\s+Channels: 16\b', capture):
        raise RuntimeError('Cannot confirm 16-channel S32_LE capture support.')
    rates = re.search(r'Rates: ([\d, ]+)', capture)  # List of sampling frequency
    if not rates or rate not in [int(v) for v in rates[1].split(',')]:
        raise RuntimeError(f'The device does not support capture at {rate} Hz.')


def mixer_snapshot(card):
    """Read all controls in ALSA order, preserving invalid states for diagnosis."""
    result = {}
    for control, count in (('Mic,0', 16), ('Mic,1', 1)):  # Manipulation & Count
        text = run_text(['amixer', '-c', card['id'], 'sget', control])
        values = re.findall(r'\[(-?\d+(?:\.\d+)?)dB\]\s+\[(on|off)\]', text)  # Extract On/Off
        result[control] = {
            'text': text,
            'db': [float(v[0]) for v in values],
            'enabled': [v[1] == 'on' for v in values],
        }
        if len(values) != count:
            raise RuntimeError(
                f'{control}: Cannot read {count} input settings. Current settings:\n{text}'
            )
    return result


def active_channels(snapshot):  # Return the on channels
    """Validate recording conditions and return enabled physical IDs (1..16)."""
    if not snapshot['Mic,1']['enabled'][0]:  # Master setting, Master On / Off
        raise RuntimeError('Master input is disabled. Check the applied settings.')
    channels = [ch + 1 for ch, enabled in enumerate(snapshot['Mic,0']['enabled']) if enabled]
    if not channels:
        raise RuntimeError(
            'No microphones are enabled. Set at least one channel to True in config.py.'
        )
    if snapshot['Mic,1']['db'][0] != 0 or any(
        snapshot['Mic,0']['db'][ch - 1] != 0 for ch in channels
    ):
        raise RuntimeError(
            'Enabled channels and master input must use 0 dB. '
            'Check the settings applied by umastart.'
        )
    return channels


def require_same_mixer(before, after):  # Get two snapshots to compare
    for control in ('Mic,0', 'Mic,1'):
        if any(before[control][field] != after[control][field] for field in ('db', 'enabled')):
            raise RuntimeError(
                'Input switches or volume changed during startup or recording. '
                'Change settings before recording. Raw audio and the initial channel selection are preserved.'
            )


@contextmanager
def device_lock(card):  # Lock UMA16 device -> Another record process can't use it simultaneously.
    """Also exclude other copies of this project before any mixer writes."""
    directory = Path.home() / '.cache' / 'uma-channel-manipulation' / 'locks'
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = re.sub(r'[^a-zA-Z0-9_-]', '_', card['id'])
    with (directory / f'{name}.lock').open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Request file lock
        except BlockingIOError as exc:
            raise RuntimeError(f'{card["id"]}: Device is in use by another UMA recorder.') from exc
        yield


def require_idle_device(card):
    """Refuse mixer writes if another application already has capture open."""
    states = sorted(Path(f'/proc/asound/card{card["index"]}/pcm0c').glob('sub*/status'))
    if not states:
        raise RuntimeError('Cannot determine whether the UMA16 capture device is idle.')
    if any(path.read_text().strip() != 'closed' for path in states):
        raise RuntimeError(
            'UMA16 is in use by another recording application. Stop that recording first.'
        )


def _control_values(card, control):  # Return ALSA control values
    text = run_text(['amixer', '-c', card['id'], 'cget', control])
    match = re.search(r'^\s*: values=([^\n]+)', text, re.M)
    if not match:
        raise RuntimeError(f'Cannot back up input settings: {control}')
    return match[1].strip()


def apply_channels(card, channel_ids):
    """Apply and verify channels at unity gain; restore controls on failure."""
    if channel_ids is None:
        raise ValueError('Specify the physical channels to enable.')
    selected = channel_ids_or_all(channel_ids)  # Check valid channels
    before = mixer_snapshot(card)
    controls = [
        f'name=Mic Capture {kind},index={index}'
        for kind in ('Volume', 'Switch')
        for index in (0, 1)
    ]
    backup = [(control, _control_values(card, control)) for control in controls]
    try:
        for control in ('Mic,0', 'Mic,1'):
            run_text(['amixer', '-c', card['id'], 'sset', control, '0dB'])  # Set the all input gain 0 dB
        values = ','.join('on' if ch in selected else 'off' for ch in range(1, CHANNELS + 1))
        # Apply the config to microphone channels
        run_text(['amixer', '-c', card['id'], 'cset', controls[2], values])
        # Turn on master switch
        run_text(['amixer', '-c', card['id'], 'cset', controls[3], 'on'])
        after = mixer_snapshot(card)
        if active_channels(after) != sorted(selected) or any(after['Mic,0']['db']):
            raise RuntimeError('Device settings do not match the requested channels and 0 dB gain.')
        return {'before': before, 'after': after}
    except Exception as exc:
        failures = []
        for control, values in reversed(backup):
            try:
                run_text(['amixer', '-c', card['id'], 'cset', control, values])
            except Exception as restore_error:
                failures.append(f'{control}: {restore_error}')
        if not failures:
            for control, values in backup:
                try:
                    if _control_values(card, control) != values:
                        failures.append(f'{control}: Device settings differ after restoration.')
                except Exception as restore_error:
                    failures.append(f'{control}: {restore_error}')
        restored = (
            'Previous input settings restored.'
            if not failures
            else 'Restoration failed: ' + '; '.join(failures)
        )
        raise RuntimeError(f'Cannot apply channel settings: {exc}\n{restored}') from exc
