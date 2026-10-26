"""Public commands. Only start/record apply channel configuration."""

import argparse
import json
import subprocess
import sys
import wave
from pathlib import Path

from . import alsa, audio, capture, control, playback
from .common import RATES, RECORDINGS
from .config import DEFAULT_CONFIG, load_config


def recording_arguments(parser, *, background=False):  # Add common arguments for start and record subcommands
    parser.add_argument(
        '--config',
        type=Path,
        default=DEFAULT_CONFIG,
        help='Python file with True/False settings for physical channels 1-16',
    )
    parser.add_argument(
        '--seconds',
        type=float,
        default=0 if background else 10,
        help='0 records until stopped, up to the single WAV size limit',
    )
    parser.add_argument('--rate', type=int, default=16000, choices=RATES)
    parser.add_argument(
        '--card', '--device', dest='card', help='ALSA card ID or number shown by umadevices'
    )
    parser.add_argument('--output', type=Path, default=RECORDINGS)
    parser.add_argument('--label', default='')
    parser.add_argument('--countdown', type=int, default=0 if background else 3)


def show_devices(args):  # setting and actual device settings
    selection = load_config(args.config)
    print(f'Config file: {selection.path}\nConfigured ON: {list(selection.active_channels)}')
    cards = [alsa.find_card(args.card)] if args.card else alsa.list_cards()
    if not cards:
        raise RuntimeError('No UMA16 device found. Check the USB connection.')
    for card in cards:
        alsa.check_stream(card, 16000)
        snapshot = alsa.mixer_snapshot(card)
        # Extract enabled channels
        enabled = [ch for ch, flag in enumerate(snapshot['Mic,0']['enabled'], 1) if flag]
        master = 'ON' if snapshot['Mic,1']['enabled'][0] else 'OFF'
        print(f'{card["index"]} | {card["id"]} | {card["device"]}')
        print(f'  Device ON: {enabled} | Master {master}')
        print(f'  umastart will enable {list(selection.active_channels)} at 0 dB input gain')
        if args.verbose:
            print(card['stream'])
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Standalone UMA16 recorder with True/False channel settings in config.py'
    )
    sub = parser.add_subparsers(dest='command', required=True)
    devices = sub.add_parser('devices', help='show configured and actual device settings')
    devices.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    devices.add_argument('--card')
    devices.add_argument('--verbose', action='store_true')
    start = sub.add_parser(
        'start', help='apply settings and record in the background; use umastop to finish'
    )
    recording_arguments(start, background=True)
    start.add_argument('device_index', nargs='?', help='ALSA card number or ID shown by umadevices')
    record = sub.add_parser(
        'record',
        help='apply settings and record in the foreground; use Ctrl+C or umastop to finish',
    )
    recording_arguments(record)
    sub.add_parser('stop', help='stop recording and wait for saving and verification')
    status = sub.add_parser('status', help='show recording status, paths, and input levels')
    status.add_argument('--json', action='store_true')
    worker = sub.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('--token', required=True)
    worker.add_argument('--lock-fd', required=True, type=int)
    player = sub.add_parser('play', help='hear all active channels or select one physical channel')
    player.add_argument('path', type=Path)
    player.add_argument(
        '--channel',
        type=int,
        help='play only this physical channel; default: average all active channels',
    )
    player.add_argument('--start', type=float, default=0)
    player.add_argument('--seconds', type=float)
    player.add_argument(
        '--check', action='store_true', help='check the interval and levels without playing audio'
    )
    player.add_argument('--gain-db', type=float, choices=(0.0,), default=0.0)
    verify = sub.add_parser('verify', help='verify every saved mono sample against the raw WAV')
    verify.add_argument('path', type=Path)
    preview = sub.add_parser(
        'preview', help='add a stereo listening WAV to an existing recording session'
    )
    preview.add_argument('path', type=Path, help='completed session directory')
    args = parser.parse_args(argv)
    try:
        if args.command in ('start', 'record'):
            capture.target_frames(args)
            if args.command == 'start' and args.device_index is not None:
                if args.card is not None:
                    raise ValueError('Use either the positional card or --card/--device, not both.')
                args.card = args.device_index
            selection = load_config(args.config)
            args.channel_config = selection.snapshot()
            print(
                f'Config: {selection.path}\nSelected microphones: {list(selection.active_channels)}',
                flush=True,
            )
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
            return playback.play(args)
        if args.command == 'verify':
            result = audio.verify_session(args.path)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'preview':
            print('Open in your audio player: ' + str(audio.preview_session(args.path)))
            return 0
    except (OSError, ValueError, RuntimeError, wave.Error, subprocess.SubprocessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\nCancelled.', file=sys.stderr)
        return 130
