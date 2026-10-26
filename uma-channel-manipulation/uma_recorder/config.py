"""Load literal True/False settings once and preserve them for a whole session."""

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

from .common import CHANNELS, ROOT

DEFAULT_CONFIG = ROOT / 'config.py'


@dataclass(frozen=True)
class ChannelConfig:
    path: str
    source: str
    enabled: tuple[bool, ...]

    @property
    def active_channels(self):  # Return a tuple of the physical channel numbers
        return tuple(ch for ch, enabled in enumerate(self.enabled, 1) if enabled)

    def snapshot(self):
        return {
            'path': self.path,
            'source': self.source,
            'sha256': hashlib.sha256(self.source.encode('utf-8')).hexdigest(),
            'channel_enabled': {str(ch): enabled for ch, enabled in enumerate(self.enabled, 1)},
        }

    @classmethod
    def from_source(cls, source, path='<config>'):
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            raise ValueError(f'Invalid config syntax: {path}:{exc.lineno}: {exc.msg}') from exc
        assignments = []
        for node in tree.body:
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue  # Module documentation is allowed; other code is not executed.
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == 'CHANNEL_ENABLED'
                and isinstance(node.value, ast.Dict)
            ):
                assignments.append(node.value)
            else:
                raise ValueError(
                    f'{path}: only CHANNEL_ENABLED = {{number: True/False, ...}} is allowed.'
                )
        if len(assignments) != 1:
            raise ValueError(f'{path}: define CHANNEL_ENABLED exactly once.')
        flags = {}
        for key, value in zip(assignments[0].keys, assignments[0].values):
            try:
                ch, enabled = ast.literal_eval(key), ast.literal_eval(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f'{path}: use integer channel numbers and literal True/False values.'
                ) from exc
            if type(ch) is not int or not 1 <= ch <= CHANNELS:
                raise ValueError(f'{path}: channel numbers must be integers from 1 to 16: {ch!r}')
            if ch in flags:
                raise ValueError(f'{path}: duplicate channel {ch}.')
            if type(enabled) is not bool:
                raise ValueError(f'{path}: channel {ch} must be True or False: {enabled!r}')
            flags[ch] = enabled
        missing = sorted(set(range(1, CHANNELS + 1)) - flags.keys())
        if missing:
            raise ValueError(f'{path}: missing channels {missing}; include all 16 entries.')
        if not any(flags.values()):
            raise ValueError(f'{path}: set at least one channel to True.')
        return cls(str(path), source, tuple(flags[ch] for ch in range(1, CHANNELS + 1)))

    @classmethod
    def from_snapshot(cls, snapshot):
        if (
            not isinstance(snapshot, dict)
            or not isinstance(snapshot.get('source'), str)
            or not isinstance(snapshot.get('path'), str)
        ):
            raise ValueError('Invalid channel configuration snapshot.')
        config = cls.from_source(snapshot['source'], snapshot['path'])
        flags = snapshot.get('channel_enabled')
        if (
            not isinstance(flags, dict)
            or any(type(flag) is not bool for flag in flags.values())
            or config.snapshot() != snapshot
        ):
            raise ValueError('Channel configuration snapshot contents or SHA-256 do not match.')
        return config


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().resolve()
    return ChannelConfig.from_source(path.read_text(encoding='utf-8'), path)
