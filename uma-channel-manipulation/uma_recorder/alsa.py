"""UMA16 discovery, mixer configuration and per-device capture exclusion."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import re

from .common import CHANNELS, run_text
from .audio import channel_ids_or_all


def list_cards():
    cards = []
    for path in sorted(Path('/proc/asound').glob('card[0-9]*')):
        card_id = (path / 'id').read_text().strip()
        stream_path = path / 'stream0'
        stream = stream_path.read_text() if stream_path.exists() else ''
        if 'uma16' in re.sub(r'[^a-z0-9]', '', card_id.lower()):
            cards.append({'index': int(path.name[4:]), 'id': card_id, 'stream': stream})
    for card in cards:
        card['device'] = f"hw:CARD={card['id']},DEV=0"
    return cards


def find_card(requested=None):
    cards = list_cards()
    selected = [c for c in cards if requested is None or str(requested) in (c['id'], str(c['index']))]
    if len(selected) != 1:
        raise RuntimeError(f"UMA16 장치를 하나로 선택할 수 없습니다: {[c['id'] for c in cards]}. USB 연결과 --card를 확인하세요.")
    return selected[0]


def check_stream(card, rate):
    capture = card['stream'].partition('Capture:')[2]
    if not re.search(r'Format: S32_LE\s+Channels: 16\b', capture):
        raise RuntimeError('UMA16의 16채널 S32_LE 입력을 확인할 수 없습니다.')
    rates = re.search(r'Rates: ([\d, ]+)', capture)
    if not rates or rate not in [int(v) for v in rates[1].split(',')]:
        raise RuntimeError(f'장치가 {rate} Hz 입력을 지원하지 않습니다.')


def mixer_snapshot(card):
    """Read master and all 16 channel controls, including muted ones.

    Keep the ALSA channel order; no signal-level threshold determines selection.
    This function only reads settings. Validation is separate so that a changed
    or invalid end state can still be saved in the session metadata.
    """
    result = {}
    for control, count in (('Mic,0', 16), ('Mic,1', 1)):
        text = run_text(['amixer', '-c', card['id'], 'sget', control])
        values = re.findall(r'\[(-?\d+(?:\.\d+)?)dB\]\s+\[(on|off)\]', text)
        result[control] = {'text': text, 'db': [float(v[0]) for v in values],
                           'enabled': [v[1] == 'on' for v in values]}
        if len(values) != count:
            raise RuntimeError(f'{control}: 입력 설정 {count}개를 읽을 수 없습니다. 현재 설정:\n{text}')
    return result


def active_channels(snapshot):
    """Validate recording conditions and return enabled physical IDs (1..16)."""
    if not snapshot['Mic,1']['enabled'][0]:
        raise RuntimeError('마스터 입력이 꺼져 있습니다. 설정 적용 결과를 확인하세요.')
    channels = [ch + 1 for ch, enabled in enumerate(snapshot['Mic,0']['enabled']) if enabled]
    if not channels:
        raise RuntimeError('켜진 마이크가 없습니다. config.py에서 하나 이상 True로 지정하세요.')
    if snapshot['Mic,1']['db'][0] != 0 or any(snapshot['Mic,0']['db'][ch - 1] != 0 for ch in channels):
        raise RuntimeError('켜진 채널과 마스터의 입력 음량은 0 dB여야 합니다. '
                           'umastart의 입력 설정 적용 결과를 확인하세요.')
    return channels


def require_same_mixer(before, after):
    for control in ('Mic,0', 'Mic,1'):
        if any(before[control][field] != after[control][field] for field in ('db', 'enabled')):
            raise RuntimeError('녹음 준비 또는 녹음 중 입력 스위치/음량이 변경됐습니다. '
                               '설정 변경은 녹음 전에 완료하세요. raw와 시작 시 선택 채널을 보존합니다.')


@contextmanager
def device_lock(card):
    """Also exclude other copies of this project before any mixer writes."""
    directory = Path.home() / '.cache' / 'uma-channel-manipulation' / 'locks'
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = re.sub(r'[^a-zA-Z0-9_-]', '_', card['id'])
    with (directory / f'{name}.lock').open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"{card['id']}: 다른 UMA 녹음기가 사용 중입니다.") from exc
        yield


def require_idle_device(card):
    """Refuse mixer writes if another application already has capture open."""
    states = sorted(Path(f"/proc/asound/card{card['index']}/pcm0c").glob('sub*/status'))
    if not states:
        raise RuntimeError('UMA16 입력 장치의 사용 상태를 확인할 수 없습니다.')
    if any(path.read_text().strip() != 'closed' for path in states):
        raise RuntimeError('UMA16이 다른 녹음 앱에서 사용 중입니다. 해당 녹음을 먼저 종료하세요.')


def _control_values(card, control):
    text = run_text(['amixer', '-c', card['id'], 'cget', control])
    match = re.search(r'^\s*: values=([^\n]+)', text, re.M)
    if not match:
        raise RuntimeError(f'입력 설정 백업 실패: {control}')
    return match[1].strip()


def apply_channels(card, channel_ids):
    """Apply physical IDs, enable the master, set unity gain, then read back.

    The caller holds the device lock and checks capture is idle. Failed setup
    restores exact raw control values; successful setup stays until next start.
    """
    selected = channel_ids_or_all(channel_ids)
    before = mixer_snapshot(card)
    controls = [f'name=Mic Capture {kind},index={index}'
                for kind in ('Volume', 'Switch') for index in (0, 1)]
    backup = [(control, _control_values(card, control)) for control in controls]
    try:
        for control in ('Mic,0', 'Mic,1'):
            run_text(['amixer', '-c', card['id'], 'sset', control, '0dB'])
        values = ','.join('on' if ch in selected else 'off' for ch in range(1, CHANNELS + 1))
        run_text(['amixer', '-c', card['id'], 'cset', controls[2], values])
        run_text(['amixer', '-c', card['id'], 'cset', controls[3], 'on'])
        after = mixer_snapshot(card)
        if active_channels(after) != sorted(selected) or any(after['Mic,0']['db']):
            raise RuntimeError('요청한 채널/0 dB 설정과 장치 응답이 다릅니다.')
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
                        failures.append(f'{control}: 복원 후 장치 응답이 다릅니다.')
                except Exception as restore_error:
                    failures.append(f'{control}: {restore_error}')
        restored = '이전 입력 설정으로 복원했습니다.' if not failures else '복원 실패: ' + '; '.join(failures)
        raise RuntimeError(f'채널 설정 적용 실패: {exc}\n{restored}') from exc
