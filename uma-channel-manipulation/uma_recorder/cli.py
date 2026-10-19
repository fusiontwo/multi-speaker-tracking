"""Public commands. Only start/record apply channel configuration."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

from . import alsa, audio, control
from .common import RATES, RECORDINGS
from .config import DEFAULT_CONFIG, load_config


def recording_arguments(parser, *, background=False):
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='1~16번의 True/False를 지정한 Python 설정 파일')
    parser.add_argument('--seconds', type=float, default=0 if background else 10,
                        help='0은 종료 명령까지 (단일 WAV 한도 적용)')
    parser.add_argument('--rate', type=int, default=16000, choices=RATES)
    parser.add_argument('--card', '--device', dest='card', help='umadevices의 ALSA 카드 ID 또는 번호')
    parser.add_argument('--output', type=Path, default=RECORDINGS)
    parser.add_argument('--label', default='')
    parser.add_argument('--countdown', type=int, default=0 if background else 3)


def show_devices(args):
    selection = load_config(args.config)
    print(f'설정 파일: {selection.path}\n설정 ON: {list(selection.active_channels)}')
    cards = [alsa.find_card(args.card)] if args.card else alsa.list_cards()
    if not cards:
        raise RuntimeError('UMA16 장치가 없습니다. USB 연결을 확인하세요.')
    for card in cards:
        alsa.check_stream(card, 16000)
        snapshot = alsa.mixer_snapshot(card)
        enabled = [ch for ch, flag in enumerate(snapshot['Mic,0']['enabled'], 1) if flag]
        master = 'ON' if snapshot['Mic,1']['enabled'][0] else 'OFF'
        print(f"{card['index']} | {card['id']} | {card['device']}")
        print(f'  현재 장치 ON: {enabled} | 마스터 {master}')
        print(f'  umastart 실행 시 설정 ON {list(selection.active_channels)} 및 입력 0 dB 적용')
        if args.verbose:
            print(card['stream'])
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='config.py의 True/False로 제어하는 독립 UMA16 녹음기')
    sub = parser.add_subparsers(dest='command', required=True)
    devices = sub.add_parser('devices', help='설정 파일과 실제 장치 상태 조회 (설정 변경 없음)')
    devices.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    devices.add_argument('--card')
    devices.add_argument('--verbose', action='store_true')
    start = sub.add_parser('start', help='채널 설정 적용 후 백그라운드 녹음; umastop으로 종료')
    recording_arguments(start, background=True)
    start.add_argument('device_index', nargs='?', help='umadevices의 ALSA 카드 번호 또는 ID')
    record = sub.add_parser('record', help='채널 설정 적용 후 전경 녹음; Ctrl+C 또는 umastop으로 종료')
    recording_arguments(record)
    sub.add_parser('stop', help='녹음 종료 및 raw + 선택 채널 저장·검증 대기')
    status = sub.add_parser('status', help='녹음 상태·경로·입력 레벨 확인')
    status.add_argument('--json', action='store_true')
    worker = sub.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('--token', required=True)
    worker.add_argument('--lock-fd', required=True, type=int)
    player = sub.add_parser('play', help='선택한 물리 채널을 추가 증폭 없이 재생')
    player.add_argument('path', type=Path)
    player.add_argument('--channel', type=int, help='그림의 1~16번; 기본은 세션의 첫 활성 채널')
    player.add_argument('--start', type=float, default=0)
    player.add_argument('--seconds', type=float)
    player.add_argument('--check', action='store_true', help='소리를 내지 않고 구간·레벨만 검사')
    player.add_argument('--gain-db', type=float, choices=(0.0,), default=0.0)
    verify = sub.add_parser('verify', help='raw와 저장된 모노 파일의 모든 샘플 재검증')
    verify.add_argument('path', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command in ('start', 'record'):
            if args.command == 'start' and args.device_index is not None:
                if args.card is not None:
                    raise ValueError('카드 위치 인자와 --card/--device 중 하나만 지정하세요.')
                args.card = args.device_index
            selection = load_config(args.config)
            args.channel_config = selection.snapshot()
            print(f'설정: {selection.path}\n선택한 마이크: {list(selection.active_channels)}', flush=True)
            return control.start(args) if args.command == 'start' else control.foreground(args)
        if args.command == 'devices':
            return show_devices(args)
        if args.command == 'stop':
            return control.stop()
        if args.command == 'status':
            state = control.status()
            if args.json:
                print(json.dumps(state, ensure_ascii=False, indent=2))
            else:
                control.print_status(state)
            return 0
        if args.command == '_worker':
            return control.worker(args.token, args.lock_fd)
        if args.command == 'play':
            return audio.play(args)
        if args.command == 'verify':
            meta = json.loads((args.path / 'metadata.json').read_text(encoding='utf-8'))
            result = audio.verify_files(args.path / meta['files']['raw'],
                                        [args.path / path for path in meta['files']['channels']],
                                        meta['verification']['raw_pcm_sha256'],
                                        meta['files'].get('channel_ids', meta.get('active_channels')))
            print(json.dumps(result, indent=2))
            return 0
    except (OSError, ValueError, RuntimeError, wave.Error, subprocess.SubprocessError) as exc:
        print(f'오류: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\n취소했습니다.', file=sys.stderr)
        return 130
