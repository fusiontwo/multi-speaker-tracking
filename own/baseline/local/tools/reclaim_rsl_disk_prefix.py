"""Release private RSL download blocks after verifying both decodes and the active metadata reader's position."""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import zlib

from reclaim_rsl_read_ranges import BASE, BLOCK, LOCKS, RANGE, ROOT
from verify_audio_archive import SOURCES, fetch_range

inputs = BASE / 'evidence/inputs'
plan_file = inputs / 'phase-rsl-disk-prefix-plan.json'
done_file = inputs / 'phase-rsl-disk-prefix-released.json'
metadata_log = ROOT / 'logs/phase-rsl-archive-metadata.log'


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix('.pending')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def live_metadata():
    pid = int(subprocess.check_output(['systemctl', '--user', 'show', 'official-phase-rsl-archive-metadata.service',
                                       '--property=MainPID', '--value'], text=True))
    proc = Path('/proc') / str(pid)
    assert pid > 0 and proc.stat().st_uid == os.getuid()
    assert str(BASE / 'tools/verify_phase_rsl_archive_metadata.py').encode() in (proc / 'cmdline').read_bytes().split(b'\0')
    assert (proc / 'fd/1').resolve(strict=True) == metadata_log
    return dict(pid=pid, start_ticks=(proc / 'stat').read_text().rsplit(')', 1)[1].split()[19])


def block_info(path):
    assert path.parent == LOCKS and not path.is_symlink()
    match = RANGE.fullmatch(path.name)
    assert match is not None
    start, end = map(int, match.groups()[:2])
    info = path.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1
    assert start % BLOCK == 0 and end - start + 1 == info.st_size == BLOCK
    return start, match[3]


class EndOfPrefix(Exception):
    pass


class ExpandedPrefix(io.RawIOBase):
    """Record exactly how many uncompressed tar bytes each verified compressed block yields."""
    def __init__(self):
        self.blocks = []
        self.decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.buffer = memoryview(b'')
        self.expanded = 0

    def readable(self):
        return True

    def readinto(self, target):
        if not self.buffer:
            start = len(self.blocks) * BLOCK
            paths = list(LOCKS.glob(f'{start:012d}-{start + BLOCK - 1:012d}.*.bin'))
            if not paths:
                raise EndOfPrefix
            path, = paths
            offset, sha = block_info(path)
            data = path.read_bytes()
            assert offset == start and hashlib.sha256(data).hexdigest() == sha
            self.buffer = memoryview(self.decoder.decompress(data))
            assert self.buffer
            self.expanded += len(self.buffer)
            self.blocks.append((path.name, self.expanded))
        copied = min(len(target), len(self.buffer))
        target[:copied] = self.buffer[:copied]
        self.buffer = self.buffer[copied:]
        return copied


def make_plan():
    handle = live_metadata()
    completed = [line.split(' ', 1)[1] for line in metadata_log.read_text().splitlines() if line.split(' ', 1)[0].isdigit()]
    assert completed and len(set(completed)) == len(completed)
    stream = ExpandedPrefix()
    matches = []
    try:
        with tarfile.open(fileobj=io.BufferedReader(stream), mode='r|', bufsize=65536) as archive:
            for member in archive:
                if member.name not in completed:
                    continue
                data = archive.extractfile(member).read()
                extracted = ROOT / 'docs/rsl2019-archive-members' / member.name
                assert extracted.read_bytes() == data and len(data) == member.size
                matches.append(dict(member=member.name, tar_end=member.offset_data + member.size,
                                    sha256=hashlib.sha256(data).hexdigest()))
    except EndOfPrefix:
        pass
    assert matches and [m['member'] for m in matches] == completed[:len(matches)]
    stop = matches[-1]['tar_end']
    names = [name for name, end in stream.blocks if end < stop]
    assert names and live_metadata() == handle
    url, size, md5 = SOURCES['rsl2019']
    corpus = read(inputs / 'phase-rsl-complete-corpus-inventory.json')
    assert (url, size, md5) == (corpus['archive_url'], corpus['archive_bytes'], corpus['archive_md5'])
    pair_file = inputs / 'phase-rsl-dev-independent.json'
    assert digest(pair_file) == corpus['pair_receipt_sha256']
    for suffix in ('', '-independent'):
        run_dir = ROOT / 'outputs' / ('phase-rsl-dev-fractional' + suffix)
        assert read(run_dir / 'recordings.json')['archive_verified']
    control = fetch_range(url, size, 0, 65535)
    with (LOCKS / names[0]).open('rb') as file:
        assert len(control) == 65536 and file.read(65536) == control
    save(plan_file, dict(reader=handle, archive_url=url, archive_sha256=corpus['archive_sha256'], archive_md5=md5,
                         paired_decode_sha256=corpus['pair_receipt_sha256'], latest_verified_member=matches[-1],
                         verified_metadata_members=matches, remote_first_65536_sha256=hashlib.sha256(control).hexdigest(),
                         block_bytes=BLOCK, disposable_disk_blocks=names))


def release(plan):
    full = inputs / 'phase-rsl-archive-metadata.json'
    if full.is_file():
        finished = read(full)
        assert finished['complete_archive_checked'] and finished['compressed_prefix_or_archive_sha256'] == plan['archive_sha256']
    else:
        assert live_metadata() == plan['reader']
    member = plan['latest_verified_member']
    assert digest(ROOT / 'docs/rsl2019-archive-members' / member['member']) == member['sha256']
    before = shutil.disk_usage(LOCKS).free
    released = []
    for name in plan['disposable_disk_blocks']:
        assert RANGE.fullmatch(name)
        path = LOCKS / name
        lock = LOCKS / (name.split('.')[0] + '.lock')
        with lock.open('rb') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            if path.exists():
                _, sha = block_info(path)
                assert digest(path) == sha
                path.unlink()
                released.append(name)
    save(done_file, dict(plan_sha256=digest(plan_file), blocks_absent=len(plan['disposable_disk_blocks']),
                         blocks_released_this_invocation=len(released), bytes_released_this_invocation=BLOCK * len(released),
                         available_before_bytes=before, available_after_bytes=shutil.disk_usage(LOCKS).free))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    assert LOCKS == LOCKS.resolve() and LOCKS.stat().st_uid == os.getuid()
    with (LOCKS / 'consumer-reclamation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not plan_file.exists():
            make_plan()
        plan = read(plan_file)
        if args.apply and not done_file.exists():
            release(plan)
        print(len(plan['disposable_disk_blocks']), plan['latest_verified_member'], done_file.is_file())
