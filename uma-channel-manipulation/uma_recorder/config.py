"""Load literal True/False settings once and preserve them for a whole session."""
import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .common import ROOT, CHANNELS

DEFAULT_CONFIG = ROOT / 'config.py'


@dataclass(frozen=True)
class ChannelConfig:
    path: str
    source: str
    enabled: tuple[bool, ...]

    @property
    def active_channels(self):
        return tuple(ch for ch, enabled in enumerate(self.enabled, 1) if enabled)

    def snapshot(self):
        return {'path': self.path, 'source': self.source,
                'sha256': hashlib.sha256(self.source.encode('utf-8')).hexdigest(),
                'channel_enabled': {str(ch): enabled for ch, enabled in enumerate(self.enabled, 1)}}

    @classmethod
    def from_source(cls, source, path='<config>'):
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            raise ValueError(f'설정 파일 문법 오류: {path}:{exc.lineno}: {exc.msg}') from exc
        assignments = []
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # Module documentation is allowed; other code is not executed.
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'CHANNEL_ENABLED'
                    and isinstance(node.value, ast.Dict)):
                assignments.append(node.value)
            else:
                raise ValueError(f'{path}: CHANNEL_ENABLED = {{번호: True/False, ...}} 형식만 사용하세요.')
        if len(assignments) != 1:
            raise ValueError(f'{path}: CHANNEL_ENABLED 딕셔너리를 정확히 한 번 정의하세요.')
        flags = {}
        for key, value in zip(assignments[0].keys, assignments[0].values):
            try:
                ch, enabled = ast.literal_eval(key), ast.literal_eval(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{path}: 번호는 정수, 값은 True 또는 False여야 합니다.') from exc
            if type(ch) is not int or not 1 <= ch <= CHANNELS:
                raise ValueError(f'{path}: 채널 번호는 1~16 정수여야 합니다: {ch!r}')
            if ch in flags:
                raise ValueError(f'{path}: 채널 {ch}이 중복됐습니다.')
            if type(enabled) is not bool:
                raise ValueError(f'{path}: 채널 {ch}은 True/False만 허용합니다: {enabled!r}')
            flags[ch] = enabled
        missing = sorted(set(range(1, CHANNELS + 1)) - flags.keys())
        if missing:
            raise ValueError(f'{path}: 빠진 채널 번호: {missing}; 1~16을 모두 지정하세요.')
        if not any(flags.values()):
            raise ValueError(f'{path}: 하나 이상의 채널을 True로 설정하세요.')
        return cls(str(path), source, tuple(flags[ch] for ch in range(1, CHANNELS + 1)))

    @classmethod
    def from_snapshot(cls, snapshot):
        config = cls.from_source(snapshot['source'], snapshot['path'])
        if config.snapshot() != snapshot:
            raise ValueError('저장된 채널 설정 스냅샷의 내용 또는 SHA-256이 다릅니다.')
        return config


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().resolve()
    return ChannelConfig.from_source(path.read_text(encoding='utf-8'), path)
